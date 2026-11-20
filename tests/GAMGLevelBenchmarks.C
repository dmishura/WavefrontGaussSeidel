#include "GAMGKernels.H"
#include "GAMGSolver.H"
#include "PolyMeshReader.H"
#include "ScheduleBuilder.H"
#include "WavefrontGaussSeidel.H"
#include "fwGAMG.H"
#include "fwMatrix.H"

#include <benchmark/benchmark.h>

#ifdef HAVE_ITTNOTIFY
#include <ittnotify.h>
#endif

#ifdef HAVE_AMDUPROF_CONTROLLER
#include <AMDProfileController.h>
#endif

#include <algorithm>
#include <array>
#include <cerrno>
#include <chrono>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <numeric>
#include <random>
#include <set>
#include <signal.h>
#include <stdexcept>
#include <string>
#include <sys/resource.h>
#include <sys/mman.h>
#include <type_traits>
#include <utility>
#include <unistd.h>
#include <vector>

#ifndef MADV_COLLAPSE
#define MADV_COLLAPSE 25
#endif

namespace gamg = smootherTest::gamg;
namespace fwgamg = smootherTest::fwgamg;
namespace harness = smootherTest::harness;

namespace
{

bool explicitHugePages = false;
bool benchmarkLduHugePages = false;
bool amdProfileRoi = false;
bool amdPcmSignalRoi = false;
bool productionIh1Only = false;
bool ih1w2WidthSweep = false;
bool ih1w3Experiment = false;
bool ih1w4Experiment = false;
bool ih1w5Experiment = false;
bool ih1w5OneShotExperiment = false;
bool ih1w5HierarchyExperiment = false;
bool ih1w5FullSolveExperiment = false;
std::string ih1w5FullSolveDiagnosticsDirectory;
bool ih1w4ExtendedRange = false;
bool releaseImpactExperiment = false;
bool coefficientPhaseSweep = false;
bool w5IndexingExperiment = false;
std::string w5IndexingReportPath;
bool w5NaturalPsiExperiment = false;
bool ih1NaturalProgressionExperiment = false;
bool ih1NaturalProgressionSkipPacked = false;
bool gsIh1WorkspaceRevalidation = false;
bool w5PackedVsGsBenchmark = false;
bool ih1BprFocusedBenchmark = false;
bool ih1RpFocusedBenchmark = false;
bool ih1RpPreflightOnly = false;
Foam::label gsIh1WorkspaceRepetitions = 7;
Foam::label gsIh1WorkspaceSweepsPerCall = 1;
Foam::label gsIh1WorkspaceTotalSweeps = 64;
std::string gsIh1WorkspaceOutputPath;
bool fixtureReconciliationExperiment = false;
std::string memoryContextMode;
Foam::label memoryContextRepetitions = 7;
Foam::label memoryContextExtraPsiBuffers = 0;
bool memoryContextAdviseExtraPsi = true;
std::string ih1NaturalProgressionReportPath;
std::string fixtureReconciliationReportPath;
std::string ih1NaturalProgressionPermutationDirectory;
bool ih1w4WidthComparison = false;
bool w4SequenceExperiment = false;
std::string w4SequenceTraceDirectory;
std::string ih1w4WidthComparisonProfile = "IH1W4_A";
std::string ih1w4Batch = "all";
std::string ih1w5W4Profile = "IH1W4_A";
std::string ih1w5TraceDirectory;
std::string ih1w5OneShotTraceDirectory;
std::string ih1w5HierarchyTraceDirectory;
std::string releaseImpactTraceDirectory;
bool permutationDumpOnly = false;
std::string benchmarkMeshName;
std::string permutationDumpDirectory;
std::string vtuneSmoother;
std::string smootherProfileCallMode = "batch";
Foam::label vtuneSweeps = 64;
Foam::label vtuneWarmupSweeps = 4;

std::vector<Foam::label> boundedWidths()
{
    if (ih1w5Experiment) return {1024};
    if (ih1w4Experiment)
        return ih1w4Batch == "adaptive"
            ? std::vector<Foam::label>{1024}
            : std::vector<Foam::label>{1024, 2048, 4096, 8192};
    if (ih1w2WidthSweep) return {64, 128, 256, 512, 1024, 2048};
    if (productionIh1Only) return {1024};
    return {64, 128, 256, 512, 1024};
}

std::vector<Foam::label> orientedWidths()
{
    return ih1w2WidthSweep
        ? boundedWidths()
        : std::vector<Foam::label>{1024};
}

std::string safeFileName(std::string value)
{
    for (char& character : value)
    {
        const unsigned char byte = static_cast<unsigned char>(character);
        if (!std::isalnum(byte) && character != '-' && character != '_')
            character = '_';
    }
    return value.empty() ? "mesh" : value;
}

template<class UInt>
void writeLittleEndian(std::ostream& output, UInt value)
{
    static_assert(std::is_unsigned_v<UInt>);
    for (std::size_t byte=0; byte<sizeof(UInt); ++byte)
    {
        output.put(static_cast<char>(value & 0xffu));
        value >>= 8;
    }
}

void writePermutationLabels
(
    std::ostream& output,
    const std::vector<Foam::label>& labels
)
{
    constexpr std::size_t chunkSize = 1u << 20;
    std::vector<std::int32_t> buffer;
    buffer.reserve(std::min(chunkSize, labels.size()));
    for (std::size_t begin=0; begin<labels.size(); begin += chunkSize)
    {
        const std::size_t end = std::min(begin + chunkSize, labels.size());
        buffer.clear();
        for (std::size_t index=begin; index<end; ++index)
            buffer.push_back(static_cast<std::int32_t>(labels[index]));
#if __BYTE_ORDER__ == __ORDER_BIG_ENDIAN__
        for (std::int32_t& value : buffer)
            value = static_cast<std::int32_t>(__builtin_bswap32(value));
#endif
        output.write
        (
            reinterpret_cast<const char*>(buffer.data()),
            static_cast<std::streamsize>(buffer.size()*sizeof(buffer.front()))
        );
    }
}

void dumpPermutation
(
    const std::filesystem::path& directory,
    const std::string& variant,
    const smootherTest::IndexKahnOrdering& ordering
)
{
    const std::size_t nCells = ordering.newToOld.size();
    if (ordering.oldToNew.size() != nCells)
        throw std::runtime_error("permutation inverse size mismatch");
    for (std::size_t row=0; row<nCells; ++row)
    {
        const Foam::label oldCell = ordering.newToOld[row];
        if (oldCell < 0 || static_cast<std::size_t>(oldCell) >= nCells)
            throw std::runtime_error("newToOld value outside cell range");
        if (ordering.oldToNew[oldCell] != static_cast<Foam::label>(row))
            throw std::runtime_error("newToOld/oldToNew are not inverse");
    }

    std::filesystem::create_directories(directory);
    const std::filesystem::path path =
        directory/(safeFileName(variant) + ".ihperm");
    std::ofstream output(path, std::ios::binary | std::ios::trunc);
    if (!output) throw std::runtime_error("cannot create " + path.string());

    output.write("IH1PERM", 8);
    writeLittleEndian<std::uint32_t>(output, 2); // format version
    writeLittleEndian<std::uint32_t>(output, 4); // stored label bytes
    writeLittleEndian<std::uint64_t>(output, nCells);
    writeLittleEndian<std::uint32_t>(output, 0); // GAMG level: fine mesh
    writeLittleEndian<std::uint32_t>(output, variant.size());
    writeLittleEndian<std::uint64_t>(output, ordering.levelStarts.size());
    output.write(variant.data(), static_cast<std::streamsize>(variant.size()));
    writePermutationLabels(output, ordering.levelStarts);
    writePermutationLabels(output, ordering.newToOld);
    writePermutationLabels(output, ordering.oldToNew);
    if (!output) throw std::runtime_error("failed writing " + path.string());

    std::cout << "GAMG permutation dump variant=" << variant
        << " level=0 cells=" << nCells << " path=" << path << '\n';
}

void dumpWavefrontSchedulePermutation
(
    const std::filesystem::path& directory,
    const std::string& variant,
    const smootherTest::WavefrontSchedule& schedule
)
{
    smootherTest::IndexKahnOrdering ordering;
    ordering.levelStarts = schedule.levelStarts;
    ordering.newToOld = schedule.waveCells;
    ordering.oldToNew.resize(ordering.newToOld.size());
    for (std::size_t row=0; row<ordering.newToOld.size(); ++row)
        ordering.oldToNew[ordering.newToOld[row]] =
            static_cast<Foam::label>(row);
    dumpPermutation(directory, variant, ordering);
}

void dumpFinePermutations
(
    const std::string& meshDirectory,
    const std::filesystem::path& outputRoot
)
{
    const smootherTest::PolyMeshTopology mesh =
        smootherTest::PolyMeshReader::read(meshDirectory);
    const std::vector<int> ownerStartsRaw = mesh.ownerStartAddressing();
    Foam::labelField ownerStarts(ownerStartsRaw.begin(), ownerStartsRaw.end());
    Foam::labelField upperAddr(mesh.neighbour.begin(), mesh.neighbour.end());
    const Foam::label nCells = static_cast<Foam::label>(mesh.nCells);
    const std::filesystem::path directory =
        outputRoot/safeFileName(benchmarkMeshName);

    for (const Foam::label width : boundedWidths())
    {
        dumpPermutation
        (
            directory,
            "IH1W" + std::to_string(width),
            smootherTest::makeIndexKahnOrdering
            (nCells, ownerStarts, upperAddr, width)
        );
    }
    dumpPermutation
    (
        directory, "IH1U",
        smootherTest::makeIndexKahnOrderingUnbounded
        (nCells, ownerStarts, upperAddr)
    );
    for (const Foam::label width : orientedWidths())
    {
        dumpPermutation
        (
            directory, "IH1W2_" + std::to_string(width),
            smootherTest::makeIndexKahnOrderingOriented
            (nCells, ownerStarts, upperAddr, width)
        );
    }
    if (ih1w3Experiment)
    {
        for (const Foam::label step : {64, 128, 256})
        {
            dumpPermutation
            (
                directory,
                "IH1W3_W1024_S" + std::to_string(step),
                smootherTest::makeIndexKahnOrderingSlidingWindow
                (nCells, ownerStarts, upperAddr, 1024, step)
            );
        }
    }
    if (ih1w4Experiment && ih1w4Batch != "fixed")
    {
        struct Controls
        {
            const char* name;
            Foam::label minWidth, targetWidth, maxWidth;
        };
        for
        (
            const Controls controls :
            {
                Controls{"IH1W4_A", 768, 1024, 1536},
                Controls{"IH1W4_B", 512, 1024, 2048},
                Controls{"IH1W4_C", 1024, 1024, 2048}
            }
        )
        {
            dumpPermutation
            (
                directory,
                controls.name,
                smootherTest::makeIndexKahnOrderingAdaptiveGap
                (
                    nCells,
                    ownerStarts,
                    upperAddr,
                    controls.minWidth,
                    controls.targetWidth,
                    controls.maxWidth
                )
            );
        }
    }
    if (ih1w5Experiment)
    {
        for (const Foam::label divisor : {4, 8})
        {
            dumpPermutation
            (
                directory,
                "IH1W5_Q" + std::to_string(divisor),
                smootherTest::makeIndexKahnOrderingReadyFractionAdaptiveGap
                (
                    nCells, ownerStarts, upperAddr, divisor
                )
            );
        }
    }
    dumpPermutation
    (
        directory, "IH1S1024",
        smootherTest::makeIndexKahnOrderingSliced
        (nCells, ownerStarts, upperAddr, 1024)
    );
    dumpPermutation
    (
        directory, "IH1C1024",
        smootherTest::makeIndexKahnOrderingContinuing
        (nCells, ownerStarts, upperAddr, 1024)
    );
    dumpPermutation
    (
        directory, "IH1C2_1024",
        smootherTest::makeIndexKahnOrderingFrontierContinuing
        (nCells, ownerStarts, upperAddr, 1024)
    );
}

void beginAmdProfileRoi()
{
    if (amdPcmSignalRoi)
    {
        if (::kill(::getppid(), SIGUSR1) != 0)
        {
            const int error = errno;
            throw std::runtime_error
            (
                "failed to signal AMDuProfPcm: "
              + std::string(std::strerror(error))
            );
        }
        // AMDuProfPcm has already created the target and counters.  Give its
        // signal handler a short interval to enable collection before the ROI.
        ::usleep(100000);
    }
    if (!amdProfileRoi) return;
#ifdef HAVE_AMDUPROF_CONTROLLER
    if (!amdProfileStrictResume())
        throw std::runtime_error
        (
            "amdProfileStrictResume failed: "
          + std::to_string(amdGetLastProfileError())
        );
#else
    throw std::runtime_error
    (
        "--gamg_amd_profile_roi requires AMDProfileController"
    );
#endif
}

void endAmdProfileRoi()
{
    if (!amdProfileRoi) return;
#ifdef HAVE_AMDUPROF_CONTROLLER
    if (!amdProfileStrictPause())
        throw std::runtime_error
        (
            "amdProfileStrictPause failed: "
          + std::to_string(amdGetLastProfileError())
        );
#endif
}

std::size_t adviseAndCollapseHugePages
(
    const std::string& name,
    const void* const data,
    const std::size_t bytes,
    const bool report
)
{
    if (!data || !bytes) return 0;

    const long pageSizeValue = ::sysconf(_SC_PAGESIZE);
    if (pageSizeValue <= 0)
        throw std::runtime_error("sysconf(_SC_PAGESIZE) failed");
    const std::uintptr_t pageSize =
        static_cast<std::uintptr_t>(pageSizeValue);
    const std::uintptr_t first = reinterpret_cast<std::uintptr_t>(data);
    const std::uintptr_t last = first + bytes;
    const std::uintptr_t begin = (first + pageSize - 1) & ~(pageSize - 1);
    const std::uintptr_t end = last & ~(pageSize - 1);
    if (end <= begin) return 0;

    void* const address = reinterpret_cast<void*>(begin);
    const std::size_t length = static_cast<std::size_t>(end - begin);
    if (::madvise(address, length, MADV_HUGEPAGE) != 0)
    {
        const int error = errno;
        throw std::runtime_error
        (
            "MADV_HUGEPAGE failed for " + name + ": "
          + std::strerror(error) + " (errno=" + std::to_string(error) + ')'
        );
    }
    constexpr std::uintptr_t hugePageSize = 2u*1024u*1024u;
    const std::uintptr_t collapseBegin =
        (first + hugePageSize - 1) & ~(hugePageSize - 1);
    const std::uintptr_t collapseEnd = last & ~(hugePageSize - 1);
    const std::size_t collapseLength = collapseEnd > collapseBegin
        ? static_cast<std::size_t>(collapseEnd - collapseBegin) : 0;
    if
    (
        collapseLength
     && ::madvise
        (
            reinterpret_cast<void*>(collapseBegin),
            collapseLength,
            MADV_COLLAPSE
        ) != 0
    )
    {
        const int error = errno;
        throw std::runtime_error
        (
            "MADV_COLLAPSE failed for " + name + ": "
          + std::strerror(error) + " (errno=" + std::to_string(error) + ')'
        );
    }
    if (report)
        std::cout << "ExplicitTHP " << name << " bytes=" << bytes
            << " advisedBytes=" << length
            << " collapseBytes=" << collapseLength
            << " MADV_HUGEPAGE=PASS MADV_COLLAPSE="
            << (collapseLength ? "PASS" : "SKIP") << '\n';
    return length;
}

template<class Container>
std::size_t adviseAndCollapseHugePages
(
    const std::string& name,
    const Container& values,
    const bool report = true
)
{
    using Value = typename Container::value_type;
    return adviseAndCollapseHugePages
    (
        name, values.data(), values.size()*sizeof(Value), report
    );
}

struct Locality
{
    double colMedian = 0;
    double colP90 = 0;
    double colP99 = 0;
    double successiveMedian = 0;
    double successiveP90 = 0;
    double successiveP99 = 0;
    double sameCacheLine = 0;
    double samePage = 0;
    std::size_t dependencyLevels = 0;
    double meanWidth = 0;
    std::size_t maxWidth = 0;
};

struct PageAlignedScalars
{
    std::vector<Foam::scalar> storage;
    Foam::scalar* data = nullptr;

    explicit PageAlignedScalars(const std::size_t count)
    :
        storage(count + 1024)
    {
        const std::uintptr_t address = reinterpret_cast<std::uintptr_t>
        (
            storage.data()
        );
        const std::uintptr_t aligned = (address + 4095u) & ~std::uintptr_t(4095u);
        data = reinterpret_cast<Foam::scalar*>(aligned);
    }
};

double percentile(std::vector<Foam::label>& values, const double fraction)
{
    if (values.empty()) return 0;
    const std::size_t index = static_cast<std::size_t>
    (
        fraction*static_cast<double>(values.size() - 1)
    );
    std::nth_element(values.begin(), values.begin() + index, values.end());
    return values[index];
}

double percentileDouble(std::vector<double> values, const double fraction)
{
    if (values.empty()) return 0;
    const std::size_t index = static_cast<std::size_t>
    (
        fraction*static_cast<double>(values.size() - 1)
    );
    std::nth_element(values.begin(), values.begin() + index, values.end());
    return values[index];
}

struct ChunkJumpStats
{
    double median = 0;
    double p90 = 0;
    double p99 = 0;
};

ChunkJumpStats chunkJumpStats(const fwgamg::Matrix& matrix)
{
    std::vector<Foam::label> jumps;
    const std::vector<Foam::label>& starts = matrix.levelStarts();
    const std::vector<Foam::label>& cells = matrix.newToOld();
    jumps.reserve(starts.size() > 2 ? starts.size() - 2 : 0);
    for (std::size_t chunk=1; chunk + 1<starts.size(); ++chunk)
    {
        const Foam::label previous = cells[starts[chunk] - 1];
        const Foam::label next = cells[starts[chunk]];
        jumps.push_back(previous > next ? previous - next : next - previous);
    }
    ChunkJumpStats result;
    result.median = percentile(jumps, 0.50);
    result.p90 = percentile(jumps, 0.90);
    result.p99 = percentile(jumps, 0.99);
    return result;
}

struct OrderingDiagnosticStats
{
    std::size_t chunks = 0;
    double chunkMin = 0;
    double chunkP10 = 0;
    double chunkP50 = 0;
    double chunkP90 = 0;
    double chunkMean = 0;
    double chunkMax = 0;
    double targetP10 = 0;
    double targetP50 = 0;
    double targetP90 = 0;
    double readyP10 = 0;
    double readyP50 = 0;
    double readyP90 = 0;
    std::uint64_t rowJumpTotal = 0;
    double rowJumpP90 = 0;
    double rowJumpP99 = 0;
    std::size_t largeJumps = 0;
};

OrderingDiagnosticStats orderingDiagnosticStats
(
    const fwgamg::Matrix& matrix,
    const std::vector<smootherTest::AdaptiveReadyChunkDiagnostic>* diagnostics,
    const double largeJumpThreshold
)
{
    OrderingDiagnosticStats result;
    std::vector<Foam::label> chunkSizes;
    std::vector<Foam::label> targets;
    std::vector<Foam::label> readySizes;
    if (diagnostics)
    {
        chunkSizes.reserve(diagnostics->size());
        targets.reserve(diagnostics->size());
        readySizes.reserve(diagnostics->size());
        for (const auto& diagnostic : *diagnostics)
        {
            chunkSizes.push_back(diagnostic.chosenChunkSize);
            targets.push_back(diagnostic.targetWidth);
            readySizes.push_back(diagnostic.readySize);
        }
    }
    else
    {
        const std::vector<Foam::label>& starts = matrix.levelStarts();
        chunkSizes.reserve(starts.empty() ? 0 : starts.size() - 1);
        for (std::size_t chunk=0; chunk + 1<starts.size(); ++chunk)
            chunkSizes.push_back(starts[chunk + 1] - starts[chunk]);
    }
    result.chunks = chunkSizes.size();
    if (!chunkSizes.empty())
    {
        result.chunkMin = *std::min_element(chunkSizes.begin(), chunkSizes.end());
        result.chunkMax = *std::max_element(chunkSizes.begin(), chunkSizes.end());
        result.chunkMean = std::accumulate
        (
            chunkSizes.begin(), chunkSizes.end(), 0.0
        )/chunkSizes.size();
        result.chunkP10 = percentile(chunkSizes, 0.10);
        result.chunkP50 = percentile(chunkSizes, 0.50);
        result.chunkP90 = percentile(chunkSizes, 0.90);
    }
    result.targetP10 = percentile(targets, 0.10);
    result.targetP50 = percentile(targets, 0.50);
    result.targetP90 = percentile(targets, 0.90);
    result.readyP10 = percentile(readySizes, 0.10);
    result.readyP50 = percentile(readySizes, 0.50);
    result.readyP90 = percentile(readySizes, 0.90);

    std::vector<Foam::label> rowJumps;
    const std::vector<Foam::label>& cells = matrix.newToOld();
    rowJumps.reserve(cells.empty() ? 0 : cells.size() - 1);
    for (std::size_t row=1; row<cells.size(); ++row)
    {
        const Foam::label jump = cells[row] > cells[row - 1]
            ? cells[row] - cells[row - 1]
            : cells[row - 1] - cells[row];
        rowJumps.push_back(jump);
        result.rowJumpTotal += static_cast<std::uint64_t>(jump);
        result.largeJumps += jump >= largeJumpThreshold;
    }
    result.rowJumpP90 = percentile(rowJumps, 0.90);
    result.rowJumpP99 = percentile(rowJumps, 0.99);
    return result;
}

double setupTotalMilliseconds(const fwgamg::LevelSetupTiming& timing)
{
    return 1e3*
    (
        timing.scheduleSeconds
      + timing.permutationSeconds
      + timing.inversePermutationSeconds
      + timing.matrixPackingSeconds
      + timing.flatEdgeMetadataSeconds
      + timing.directFlatEdgeMetadataSeconds
    );
}

struct OrientedChunkStats
{
    std::size_t total = 0;
    std::size_t reversed = 0;
    bool valid = true;
};

OrientedChunkStats orientedChunkStats
(
    const fwgamg::Matrix& bounded,
    const fwgamg::Matrix& oriented
)
{
    OrientedChunkStats result;
    if (bounded.levelStarts() != oriented.levelStarts())
    {
        result.valid = false;
        return result;
    }
    const auto& starts = bounded.levelStarts();
    const auto& left = bounded.newToOld();
    const auto& right = oriented.newToOld();
    if (left.size() != right.size())
    {
        result.valid = false;
        return result;
    }
    result.total = starts.empty() ? 0 : starts.size() - 1;
    for (std::size_t chunk=0; chunk<result.total; ++chunk)
    {
        const std::size_t begin = starts[chunk];
        const std::size_t end = starts[chunk + 1];
        const bool ascending = std::equal
        (
            left.begin() + begin, left.begin() + end,
            right.begin() + begin
        );
        const bool descending = std::equal
        (
            left.begin() + begin, left.begin() + end,
            std::make_reverse_iterator(right.begin() + end)
        );
        if (!ascending && !descending)
        {
            result.valid = false;
            return result;
        }
        if (!ascending && descending) ++result.reversed;
    }
    return result;
}

std::vector<std::size_t> naturalDependencyWidths(const gamg::GAMGMatrix& matrix)
{
    std::vector<Foam::label> levels(matrix.nCells(), 0);
    for (Foam::label face=0; face<matrix.nFaces(); ++face)
        levels[matrix.upperAddr()[face]] = std::max
        (
            levels[matrix.upperAddr()[face]],
            levels[matrix.lowerAddr()[face]] + 1
        );
    const Foam::label count = *std::max_element(levels.begin(), levels.end()) + 1;
    std::vector<std::size_t> widths(count, 0);
    for (const Foam::label level : levels) ++widths[level];
    return widths;
}

std::vector<std::size_t> naturalDependencyWidths(const fwgamg::Matrix& matrix)
{
    std::vector<Foam::label> levels(matrix.nCells(), 0);
    for (Foam::label row=0; row<matrix.nCells(); ++row)
        for
        (
            Foam::label p=matrix.rowStarts()[row];
            p<matrix.rowStarts()[row + 1];
            ++p
        )
            if (matrix.cols()[p] > row)
                levels[matrix.cols()[p]] = std::max
                (
                    levels[matrix.cols()[p]], levels[row] + 1
                );
    const Foam::label count = *std::max_element(levels.begin(), levels.end()) + 1;
    std::vector<std::size_t> widths(count, 0);
    for (const Foam::label level : levels) ++widths[level];
    return widths;
}

Locality locality
(
    const fwgamg::Matrix& matrix,
    const std::vector<std::size_t>& dependencyWidths
)
{
    std::vector<Foam::label> colDistances;
    std::vector<Foam::label> successiveDistances;
    colDistances.reserve(matrix.cols().size());
    successiveDistances.reserve(matrix.cols().size());
    std::size_t sameLine = 0;
    std::size_t samePage = 0;
    for (Foam::label row=0; row<matrix.nCells(); ++row)
    {
        const Foam::label begin = matrix.rowStarts()[row];
        const Foam::label end = matrix.rowStarts()[row + 1];
        for (Foam::label p=begin; p<end; ++p)
            colDistances.push_back(std::abs(matrix.cols()[p] - row));
        for (Foam::label p=begin + 1; p<end; ++p)
        {
            const Foam::label previous = matrix.cols()[p - 1];
            const Foam::label current = matrix.cols()[p];
            successiveDistances.push_back(std::abs(current - previous));
            if (previous/8 == current/8) ++sameLine;
            if (previous/512 == current/512) ++samePage;
        }
    }
    Locality result;
    result.colMedian = percentile(colDistances, 0.50);
    result.colP90 = percentile(colDistances, 0.90);
    result.colP99 = percentile(colDistances, 0.99);
    result.successiveMedian = percentile(successiveDistances, 0.50);
    result.successiveP90 = percentile(successiveDistances, 0.90);
    result.successiveP99 = percentile(successiveDistances, 0.99);
    if (!successiveDistances.empty())
    {
        result.sameCacheLine = 100.0*sameLine/successiveDistances.size();
        result.samePage = 100.0*samePage/successiveDistances.size();
    }
    result.dependencyLevels = dependencyWidths.size();
    if (!dependencyWidths.empty())
    {
        result.meanWidth = static_cast<double>(matrix.nCells())
            /dependencyWidths.size();
        result.maxWidth = *std::max_element
        (
            dependencyWidths.begin(), dependencyWidths.end()
        );
    }
    return result;
}

gamg::GAMGControls controls()
{
    gamg::GAMGControls result;
    result.relativeTolerance = 0;
    result.tolerance = 1e-8;
    result.maxIterations = 100;
    return result;
}

fwgamg::Controls fwControls()
{
    fwgamg::Controls result;
    result.gamg = controls();
    result.width = 1024;
    return result;
}

fwgamg::Controls hierarchyControls
(
    const fwgamg::RowOrdering ordering,
    const fwgamg::CoarseRenumbering renumbering
)
{
    fwgamg::Controls result = fwControls();
    result.rowOrdering = ordering;
    result.coarseRenumbering = renumbering;
    return result;
}

fwgamg::NativeMatrixData nativeData(const gamg::GAMGMatrix& matrix)
{
    fwgamg::NativeMatrixData result;
    result.nCells = matrix.nCells();
    result.lowerAddr = matrix.lowerAddr();
    result.upperAddr = matrix.upperAddr();
    result.diag = matrix.diag();
    result.upper = matrix.upper();
    return result;
}

class AlignedCoefficientShiftBuffer
{
    void* allocation_ = nullptr;
    std::size_t coefficientCount_ = 0;

public:
    explicit AlignedCoefficientShiftBuffer(const std::size_t count)
    :
        coefficientCount_(count)
    {
        if (posix_memalign
            (
                &allocation_, 64,
                (coefficientCount_ + 7)*sizeof(Foam::scalar)
            ) != 0)
            throw std::bad_alloc();
    }

    AlignedCoefficientShiftBuffer(const AlignedCoefficientShiftBuffer&) = delete;
    AlignedCoefficientShiftBuffer& operator=(const AlignedCoefficientShiftBuffer&) = delete;

    ~AlignedCoefficientShiftBuffer() { std::free(allocation_); }

    Foam::scalar* alignedBase() noexcept
    {
        return static_cast<Foam::scalar*>(allocation_);
    }

    const Foam::scalar* data(const std::size_t offset) const noexcept
    {
        return static_cast<const Foam::scalar*>(allocation_) + offset;
    }

    std::size_t bytes() const noexcept
    {
        return (coefficientCount_ + 7)*sizeof(Foam::scalar);
    }

    void copyToOffset
    (
        const std::size_t offset,
        const std::vector<Foam::scalar>& coefficients
    )
    {
        if (offset > 7 || coefficients.size() != coefficientCount_)
            throw std::runtime_error("invalid coefficient phase copy");
        std::copy
        (
            coefficients.begin(), coefficients.end(),
            alignedBase() + offset
        );
    }
};

struct CoefficientPhaseProblem
{
    smootherTest::PolyMeshTopology mesh;
    Foam::lduMatrix fineMatrix;
    gamg::GAMGMatrix ldu;
    fwgamg::LevelSetupTiming setup;
    fwgamg::Matrix matrix;
    Foam::scalarField source;
    Foam::scalarField psi;
    AlignedCoefficientShiftBuffer shiftedCoefficients;

    explicit CoefficientPhaseProblem(const std::string& meshDirectory)
    :
        mesh(smootherTest::PolyMeshReader::read(meshDirectory)),
        fineMatrix(harness::makeMatrix(mesh)),
        ldu(gamg::GAMGMatrix::fromLduMatrix(fineMatrix)),
        matrix(fwgamg::Matrix::build(nativeData(ldu), 1024, &setup)),
        source(matrix.nCells()),
        psi(matrix.nCells(), 0.0),
        shiftedCoefficients(matrix.coeffs().size())
    {
        for (Foam::label row=0; row<matrix.nCells(); ++row)
        {
            const Foam::label oldCell = matrix.newToOld()[row];
            source[row] = 0.75 + std::sin(0.019*oldCell)
                + 0.2*std::cos(0.071*oldCell);
        }
        shiftedCoefficients.copyToOffset(0, matrix.coeffs());
    }
};

struct SmootherProfileProblem
{
    smootherTest::PolyMeshTopology mesh;
    Foam::lduMatrix fineMatrix;
    gamg::GAMGMatrix ldu;
    smootherTest::WavefrontSchedule originalIh1;
    fwgamg::Matrix ih1;
    fwgamg::Matrix ih1w2;
    Foam::scalarField naturalSource;
    Foam::scalarField ih1Source;
    Foam::scalarField ih1w2Source;

    explicit SmootherProfileProblem(const std::string& meshDirectory)
    :
        mesh(smootherTest::PolyMeshReader::read(meshDirectory)),
        fineMatrix(harness::makeMatrix(mesh)),
        ldu(gamg::GAMGMatrix::fromLduMatrix(fineMatrix)),
        originalIh1(harness::makeWavefrontSchedule
        (
            mesh, fineMatrix, harness::constructMinimalWavefronts(mesh)
        )),
        ih1(fwgamg::Matrix::build(nativeData(ldu), 1024)),
        ih1w2(fwgamg::Matrix::buildOriented(nativeData(ldu), 1024)),
        naturalSource(ldu.nCells()),
        ih1Source(ldu.nCells()),
        ih1w2Source(ldu.nCells())
    {
        for (Foam::label cell=0; cell<ldu.nCells(); ++cell)
        {
            naturalSource[cell] = 0.75 + std::sin(0.019*cell)
                + 0.2*std::cos(0.071*cell);
        }
        for (Foam::label row=0; row<ih1.nCells(); ++row)
            ih1Source[row] = naturalSource[ih1.newToOld()[row]];
        for (Foam::label row=0; row<ih1w2.nCells(); ++row)
            ih1w2Source[row] = naturalSource[ih1w2.newToOld()[row]];
    }
};

std::uint64_t hashLabels(const std::vector<Foam::label>& values);

// One W5 packed smoother representation, paired with precomputed column and
// row maps for natural-space and existing fw-space fields.  Coefficients,
// diagonal, row starts, and arithmetic traversal are shared by both variants.
struct W5IndexingProblem
{
    smootherTest::PolyMeshTopology mesh;
    Foam::lduMatrix fineMatrix;
    gamg::GAMGMatrix ldu;
    fwgamg::Matrix fwIndexing;
    fwgamg::Matrix w5;
    Foam::scalarField naturalSource;
    Foam::scalarField naturalInitialPsi;
    Foam::scalarField fwSource;
    Foam::scalarField fwInitialPsi;
    std::vector<Foam::label> naturalRows;
    std::vector<Foam::label> fwRows;
    std::vector<Foam::label> naturalColumns;
    std::vector<Foam::label> fwColumns;
    std::uint64_t w5Hash = 0;
    std::uint64_t naturalToFwHash = 0;
    std::uint64_t fwToNaturalHash = 0;
    std::uint64_t naturalColumnsHash = 0;
    std::uint64_t fwColumnsHash = 0;
    std::size_t changedFwPositions = 0;
    double fwIndexingSetupMs = 0.0;
    double orderingSetupMs = 0.0;
    double mapSetupMs = 0.0;
    double maxAbsDifference = 0.0;
    bool bitwiseEqual = false;

    explicit W5IndexingProblem(const std::string& meshDirectory)
    :
        mesh(smootherTest::PolyMeshReader::read(meshDirectory)),
        fineMatrix(harness::makeMatrix(mesh)),
        ldu(gamg::GAMGMatrix::fromLduMatrix(fineMatrix)),
        fwIndexing(),
        w5(),
        naturalSource(ldu.nCells()),
        naturalInitialPsi(ldu.nCells()),
        fwSource(ldu.nCells()),
        fwInitialPsi(ldu.nCells())
    {
        const fwgamg::NativeMatrixData native = nativeData(ldu);
        const auto fwBegin = std::chrono::steady_clock::now();
        fwIndexing = fwgamg::Matrix::build(native, 1024);
        fwIndexingSetupMs = std::chrono::duration<double, std::milli>
        (
            std::chrono::steady_clock::now() - fwBegin
        ).count();
        const auto orderingBegin = std::chrono::steady_clock::now();
        smootherTest::OneShotGapExpansionDiagnostics diagnostics;
        w5 = fwgamg::Matrix::buildOneShotAdaptiveGap
        (
            native, &diagnostics, nullptr, false, false, false
        );
        orderingSetupMs = std::chrono::duration<double, std::milli>
        (
            std::chrono::steady_clock::now() - orderingBegin
        ).count();

        const auto mapBegin = std::chrono::steady_clock::now();
        const std::size_t n = static_cast<std::size_t>(ldu.nCells());
        const auto& naturalToFw = fwIndexing.oldToNew();
        const auto& fwToNatural = fwIndexing.newToOld();
        const auto& w5ToNatural = w5.newToOld();
        if (naturalToFw.size() != n || fwToNatural.size() != n
         || w5ToNatural.size() != n || w5.oldToNew().size() != n)
            throw std::runtime_error("W5 indexing map size mismatch");

        std::vector<unsigned char> seenFw(n, 0), seenW5(n, 0);
        for (std::size_t cell=0; cell<n; ++cell)
        {
            const Foam::label fw = naturalToFw[cell];
            const Foam::label naturalCell = fwToNatural[cell];
            const Foam::label w5Cell = w5ToNatural[cell];
            if (fw < 0 || static_cast<std::size_t>(fw) >= n
             || naturalCell < 0 || static_cast<std::size_t>(naturalCell) >= n
             || w5Cell < 0 || static_cast<std::size_t>(w5Cell) >= n
             || fwToNatural[fw] != static_cast<Foam::label>(cell)
             || naturalToFw[naturalCell] != static_cast<Foam::label>(cell)
             || w5.oldToNew()[w5Cell] != static_cast<Foam::label>(cell)
             || seenFw[fw]++ || seenW5[w5Cell]++)
                throw std::runtime_error("W5/natural/fw maps are not bijections");
            changedFwPositions += naturalToFw[cell] != static_cast<Foam::label>(cell);
        }

        naturalRows.resize(n);
        fwRows.resize(n);
        for (std::size_t row=0; row<n; ++row)
        {
            naturalRows[row] = w5ToNatural[row];
            fwRows[row] = naturalToFw[naturalRows[row]];
        }
        naturalColumns.resize(w5.cols().size());
        fwColumns.resize(w5.cols().size());
        for (std::size_t p=0; p<w5.cols().size(); ++p)
        {
            const Foam::label w5Col = w5.cols()[p];
            if (w5Col < 0 || static_cast<std::size_t>(w5Col) >= n)
                throw std::runtime_error("W5 packed column out of range");
            naturalColumns[p] = w5ToNatural[w5Col];
            fwColumns[p] = naturalToFw[naturalColumns[p]];
        }
        mapSetupMs = std::chrono::duration<double, std::milli>
        (
            std::chrono::steady_clock::now() - mapBegin
        ).count();

        for (Foam::label cell=0; cell<ldu.nCells(); ++cell)
        {
            naturalSource[cell] = 0.75 + std::sin(0.019*cell)
                + 0.2*std::cos(0.071*cell);
            naturalInitialPsi[cell] = 0.125 + std::cos(0.013*cell)
                - 0.1*std::sin(0.037*cell);
            const Foam::label fw = naturalToFw[cell];
            fwSource[fw] = naturalSource[cell];
            fwInitialPsi[fw] = naturalInitialPsi[cell];
        }

        w5Hash = hashLabels(w5.newToOld());
        naturalToFwHash = hashLabels(naturalToFw);
        fwToNaturalHash = hashLabels(fwToNatural);
        naturalColumnsHash = hashLabels(naturalColumns);
        fwColumnsHash = hashLabels(fwColumns);
        validate();
    }

    void validate()
    {
        Foam::scalarField naturalPsi = naturalInitialPsi;
        Foam::scalarField fwPsi = fwInitialPsi;
        for (Foam::label sweep=0; sweep<3; ++sweep)
        {
            w5.smoothMappedRows
            (
                naturalPsi, naturalSource, naturalRows, naturalColumns,
                1, true
            );
            w5.smoothMappedRows
            (
                fwPsi, fwSource, fwRows, fwColumns, 1, true
            );
        }
        Foam::scalarField fwInNatural(fwPsi.size());
        for (std::size_t fw=0; fw<fwIndexing.newToOld().size(); ++fw)
            fwInNatural[fwIndexing.newToOld()[fw]] = fwPsi[fw];
        for (std::size_t cell=0; cell<naturalPsi.size(); ++cell)
            maxAbsDifference = std::max
            (
                maxAbsDifference,
                std::abs(naturalPsi[cell] - fwInNatural[cell])
            );
        bitwiseEqual = naturalPsi.size() == fwInNatural.size()
            && std::memcmp
               (
                   naturalPsi.data(), fwInNatural.data(),
                   naturalPsi.size()*sizeof(Foam::scalar)
               ) == 0;
        if (!bitwiseEqual)
            throw std::runtime_error
                ("natural/fw W5 result is not bitwise identical");
    }
};

struct Problem
{
    struct WidthSweep
    {
        Foam::label width = 0;
        std::vector<fwgamg::Matrix> matrices;
        std::vector<Foam::scalarField> sources;
        std::vector<fwgamg::LevelSetupTiming> setup;
    };

    struct AdaptiveGapSweep
    {
        std::string name;
        Foam::label minWidth = 0;
        Foam::label targetWidth = 0;
        Foam::label maxWidth = 0;
        std::vector<fwgamg::Matrix> matrices;
        std::vector<Foam::scalarField> sources;
        std::vector<fwgamg::LevelSetupTiming> setup;
    };

    struct ReadyFractionSweep
    {
        std::string name;
        Foam::label divisor = 0;
        fwgamg::Matrix matrix;
        Foam::scalarField source;
        fwgamg::LevelSetupTiming setup;
        std::vector<smootherTest::AdaptiveReadyChunkDiagnostic> diagnostics;
        bool deterministic = false;
    };

    smootherTest::PolyMeshTopology mesh;
    Foam::lduMatrix fineMatrix;
    gamg::GAMGSolver baseline;
    fwgamg::Solver reordered;
    fwgamg::Solver localNatural;
    fwgamg::Solver localIndex;
    std::vector<fwgamg::Matrix> natural;
    std::vector<fwgamg::LevelSetupTiming> naturalSetup;
    std::vector<Foam::scalarField> naturalSource;
    std::vector<Foam::scalarField> reorderedSource;
    std::vector<Foam::scalarField> localNaturalSource;
    std::vector<Foam::scalarField> localIndexSource;
    std::vector<WidthSweep> widthSweeps;
    std::vector<fwgamg::Matrix> unboundedMatrices;
    std::vector<Foam::scalarField> unboundedSources;
    std::vector<WidthSweep> orientedWidthSweeps;
    std::vector<WidthSweep> slidingWindowSweeps;
    std::vector<AdaptiveGapSweep> adaptiveGapSweeps;
    std::vector<ReadyFractionSweep> readyFractionSweeps;
    std::vector<fwgamg::Matrix> slicedMatrices;
    std::vector<Foam::scalarField> slicedSources;
    std::vector<fwgamg::Matrix> continuingMatrices;
    std::vector<Foam::scalarField> continuingSources;
    std::vector<fwgamg::Matrix> frontierContinuingMatrices;
    std::vector<Foam::scalarField> frontierContinuingSources;

    explicit Problem(const std::string& meshDirectory)
    :
        mesh(smootherTest::PolyMeshReader::read(meshDirectory)),
        fineMatrix(harness::makeMatrix(mesh)),
        baseline(fineMatrix, controls()),
        reordered(fineMatrix, fwControls()),
        localNatural
        (
            fineMatrix,
            hierarchyControls
            (
                fwgamg::RowOrdering::Natural,
                fwgamg::CoarseRenumbering::MinimumFineIndex
            )
        ),
        localIndex
        (
            fineMatrix,
            hierarchyControls
            (
                fwgamg::RowOrdering::IndexKahn,
                fwgamg::CoarseRenumbering::MinimumFineIndex
            )
        )
    {
        natural.reserve(baseline.matrices().size());
        naturalSetup.reserve(baseline.matrices().size());
        naturalSource.reserve(baseline.matrices().size());
        reorderedSource.reserve(baseline.matrices().size());
        localNaturalSource.reserve(baseline.matrices().size());
        localIndexSource.reserve(baseline.matrices().size());
        for (std::size_t level=0; level<baseline.matrices().size(); ++level)
        {
            const gamg::GAMGMatrix& matrix = baseline.matrices()[level];
            fwgamg::LevelSetupTiming setup;
            natural.push_back
            (
                fwgamg::Matrix::buildNatural
                (
                    nativeData(matrix), &setup, true, true, true
                )
            );
            naturalSetup.push_back(setup);
            Foam::scalarField source(matrix.nCells());
            for (Foam::label cell=0; cell<matrix.nCells(); ++cell)
                source[cell] = 0.75 + std::sin(0.019*cell)
                    + 0.2*std::cos(0.071*cell);
            naturalSource.push_back(source);
            reorderedSource.push_back(reordered.toFw(source, level));
            Foam::scalarField localNaturalField(matrix.nCells());
            Foam::scalarField localIndexField(matrix.nCells());
            for (Foam::label row=0; row<matrix.nCells(); ++row)
            {
                localNaturalField[row] = 0.75 + std::sin(0.019*row)
                    + 0.2*std::cos(0.071*row);
                localIndexField[row] = localNaturalField[row];
            }
            localNaturalSource.push_back(std::move(localNaturalField));
            localIndexSource.push_back(std::move(localIndexField));
        }

        for (const Foam::label width : boundedWidths())
        {
            WidthSweep variant;
            variant.width = width;
            variant.matrices.reserve(baseline.matrices().size());
            variant.sources.reserve(baseline.matrices().size());
            variant.setup.reserve(baseline.matrices().size());
            for
            (
                std::size_t level=0;
                level<baseline.matrices().size();
                ++level
            )
            {
                fwgamg::LevelSetupTiming setup;
                variant.matrices.push_back
                (
                    fwgamg::Matrix::build
                    (
                        nativeData(baseline.matrices()[level]), width, &setup
                    )
                );
                variant.setup.push_back(setup);
                const fwgamg::Matrix& matrix = variant.matrices.back();
                Foam::scalarField source(matrix.nCells());
                for (Foam::label row=0; row<matrix.nCells(); ++row)
                {
                    source[row] =
                        naturalSource[level][matrix.newToOld()[row]];
                }
                variant.sources.push_back(std::move(source));
            }
            widthSweeps.push_back(std::move(variant));
        }

        unboundedMatrices.reserve(baseline.matrices().size());
        unboundedSources.reserve(baseline.matrices().size());
        for (std::size_t level=0; level<baseline.matrices().size(); ++level)
        {
            unboundedMatrices.push_back
            (
                fwgamg::Matrix::buildUnbounded
                (
                    nativeData(baseline.matrices()[level])
                )
            );
            const fwgamg::Matrix& matrix = unboundedMatrices.back();
            Foam::scalarField source(matrix.nCells());
            for (Foam::label row=0; row<matrix.nCells(); ++row)
                source[row] = naturalSource[level][matrix.newToOld()[row]];
            unboundedSources.push_back(std::move(source));
        }

        for (const Foam::label width : orientedWidths())
        {
            WidthSweep variant;
            variant.width = width;
            variant.matrices.reserve(baseline.matrices().size());
            variant.sources.reserve(baseline.matrices().size());
            for
            (
                std::size_t level=0;
                level<baseline.matrices().size();
                ++level
            )
            {
                variant.matrices.push_back
                (
                    fwgamg::Matrix::buildOriented
                    (
                        nativeData(baseline.matrices()[level]), width
                    )
                );
                const fwgamg::Matrix& matrix = variant.matrices.back();
                Foam::scalarField source(matrix.nCells());
                for (Foam::label row=0; row<matrix.nCells(); ++row)
                    source[row] = naturalSource[level][matrix.newToOld()[row]];
                variant.sources.push_back(std::move(source));
            }
            orientedWidthSweeps.push_back(std::move(variant));
        }

        if (ih1w3Experiment)
        {
            for (const Foam::label step : {64, 128, 256})
            {
                WidthSweep variant;
                variant.width = step;
                variant.matrices.reserve(baseline.matrices().size());
                variant.sources.reserve(baseline.matrices().size());
                for
                (
                    std::size_t level=0;
                    level<baseline.matrices().size();
                    ++level
                )
                {
                    variant.matrices.push_back
                    (
                        fwgamg::Matrix::buildSlidingWindow
                        (
                            nativeData(baseline.matrices()[level]),
                            1024,
                            step
                        )
                    );
                    const fwgamg::Matrix& matrix = variant.matrices.back();
                    Foam::scalarField source(matrix.nCells());
                    for (Foam::label row=0; row<matrix.nCells(); ++row)
                    {
                        source[row] =
                            naturalSource[level][matrix.newToOld()[row]];
                    }
                    variant.sources.push_back(std::move(source));
                }
                slidingWindowSweeps.push_back(std::move(variant));
            }
        }

        if
        (
            (ih1w4Experiment && ih1w4Batch != "fixed")
         || ih1w5Experiment
        )
        {
            struct Controls
            {
                const char* name;
                Foam::label minWidth, targetWidth, maxWidth;
            };
            const std::vector<Controls> allConfigurations
            {
                Controls{"IH1W4_A", 768, 1024, 1536},
                Controls{"IH1W4_B", 512, 1024, 2048},
                Controls{"IH1W4_C", 1024, 1024, 2048}
            };
            std::vector<Controls> configurations;
            if (ih1w5Experiment)
            {
                for (const Controls controls : allConfigurations)
                    if (controls.name == ih1w5W4Profile)
                        configurations.push_back(controls);
                if (configurations.empty())
                    throw std::runtime_error("invalid IH1W5 W4 profile");
            }
            else
                configurations = allConfigurations;
            for
            (
                const Controls controls : configurations
            )
            {
                AdaptiveGapSweep variant;
                variant.name = controls.name;
                variant.minWidth = controls.minWidth;
                variant.targetWidth = controls.targetWidth;
                variant.maxWidth = controls.maxWidth;
                variant.matrices.reserve(baseline.matrices().size());
                variant.sources.reserve(baseline.matrices().size());
                variant.setup.reserve(baseline.matrices().size());
                const std::size_t buildLevels = ih1w5Experiment
                    ? 1 : baseline.matrices().size();
                for
                (
                    std::size_t level=0;
                    level<buildLevels;
                    ++level
                )
                {
                    fwgamg::LevelSetupTiming setup;
                    variant.matrices.push_back
                    (
                        fwgamg::Matrix::buildAdaptiveGap
                        (
                            nativeData(baseline.matrices()[level]),
                            controls.minWidth,
                            controls.targetWidth,
                            controls.maxWidth,
                            &setup
                        )
                    );
                    variant.setup.push_back(setup);
                    const fwgamg::Matrix& matrix = variant.matrices.back();
                    Foam::scalarField source(matrix.nCells());
                    for (Foam::label row=0; row<matrix.nCells(); ++row)
                        source[row] =
                            naturalSource[level][matrix.newToOld()[row]];
                    variant.sources.push_back(std::move(source));
                }
                adaptiveGapSweeps.push_back(std::move(variant));
            }
        }

        if (ih1w5Experiment)
        {
            const gamg::GAMGMatrix& level0 = baseline.matrices()[0];
            const fwgamg::NativeMatrixData native = nativeData(level0);
            Foam::labelField ownerStarts(level0.nCells() + 1, 0);
            for (const Foam::label owner : level0.lowerAddr())
                ++ownerStarts[owner + 1];
            for (Foam::label cell=0; cell<level0.nCells(); ++cell)
                ownerStarts[cell + 1] += ownerStarts[cell];
            for (const Foam::label divisor : {4, 8})
            {
                ReadyFractionSweep variant;
                variant.name = "IH1W5_Q" + std::to_string(divisor);
                variant.divisor = divisor;
                variant.matrix = fwgamg::Matrix::buildReadyFractionAdaptiveGap
                (
                    native, divisor, &variant.diagnostics, &variant.setup
                );
                variant.source.resize(variant.matrix.nCells());
                for (Foam::label row=0; row<variant.matrix.nCells(); ++row)
                    variant.source[row] =
                        naturalSource.front()[variant.matrix.newToOld()[row]];
                const smootherTest::IndexKahnOrdering repeated =
                    smootherTest::makeIndexKahnOrderingReadyFractionAdaptiveGap
                    (
                        level0.nCells(), ownerStarts, level0.upperAddr(), divisor
                    );
                variant.deterministic =
                    repeated.newToOld == variant.matrix.newToOld()
                 && repeated.levelStarts == variant.matrix.levelStarts();
                readyFractionSweeps.push_back(std::move(variant));
            }
        }

        slicedMatrices.reserve(baseline.matrices().size());
        slicedSources.reserve(baseline.matrices().size());
        for (std::size_t level=0; level<baseline.matrices().size(); ++level)
        {
            slicedMatrices.push_back
            (
                fwgamg::Matrix::buildSliced
                (
                    nativeData(baseline.matrices()[level]), 1024
                )
            );
            const fwgamg::Matrix& matrix = slicedMatrices.back();
            Foam::scalarField source(matrix.nCells());
            for (Foam::label row=0; row<matrix.nCells(); ++row)
                source[row] = naturalSource[level][matrix.newToOld()[row]];
            slicedSources.push_back(std::move(source));
        }

        continuingMatrices.reserve(baseline.matrices().size());
        continuingSources.reserve(baseline.matrices().size());
        for (std::size_t level=0; level<baseline.matrices().size(); ++level)
        {
            continuingMatrices.push_back
            (
                fwgamg::Matrix::buildContinuing
                (
                    nativeData(baseline.matrices()[level]), 1024
                )
            );
            const fwgamg::Matrix& matrix = continuingMatrices.back();
            Foam::scalarField source(matrix.nCells());
            for (Foam::label row=0; row<matrix.nCells(); ++row)
                source[row] = naturalSource[level][matrix.newToOld()[row]];
            continuingSources.push_back(std::move(source));
        }

        frontierContinuingMatrices.reserve(baseline.matrices().size());
        frontierContinuingSources.reserve(baseline.matrices().size());
        for (std::size_t level=0; level<baseline.matrices().size(); ++level)
        {
            frontierContinuingMatrices.push_back
            (
                fwgamg::Matrix::buildFrontierContinuing
                (
                    nativeData(baseline.matrices()[level]), 1024
                )
            );
            const fwgamg::Matrix& matrix =
                frontierContinuingMatrices.back();
            Foam::scalarField source(matrix.nCells());
            for (Foam::label row=0; row<matrix.nCells(); ++row)
                source[row] = naturalSource[level][matrix.newToOld()[row]];
            frontierContinuingSources.push_back(std::move(source));
        }
    }
};

// Memory-bounded L0-only fixture for the IH1W5 portability sweep.  Keeping
// this separate avoids constructing unrelated full GAMG hierarchy views in
// every process-isolated runner task.
struct Ih1w5FocusedProblem
{
    struct Variant
    {
        std::string name;
        Foam::label width = 0;
        Foam::label minWidth = 0, targetWidth = 0, maxWidth = 0;
        bool adaptiveGap = false;
        bool oneShotAdaptiveGap = false;
        fwgamg::Matrix matrix;
        Foam::scalarField source;
        fwgamg::LevelSetupTiming setup;
        std::vector<smootherTest::AdaptiveReadyChunkDiagnostic> diagnostics;
        smootherTest::OneShotGapExpansionDiagnostics oneShotDiagnostics;
        std::uint64_t referencePermutationHash = 0;
        bool deterministic = true;
    };

    smootherTest::PolyMeshTopology mesh;
    Foam::lduMatrix fineMatrix;
    gamg::GAMGMatrix ldu;
    Foam::scalarField naturalSource;
    std::vector<std::size_t> naturalWidths;
    std::vector<Variant> variants;

    explicit Ih1w5FocusedProblem(const std::string& meshDirectory)
    :
        mesh(smootherTest::PolyMeshReader::read(meshDirectory)),
        fineMatrix(harness::makeMatrix(mesh)),
        ldu(gamg::GAMGMatrix::fromLduMatrix(fineMatrix)),
        naturalSource(ldu.nCells()),
        naturalWidths(naturalDependencyWidths(ldu))
    {
        for (Foam::label cell=0; cell<ldu.nCells(); ++cell)
            naturalSource[cell] = 0.75 + std::sin(0.019*cell)
                + 0.2*std::cos(0.071*cell);

        const fwgamg::NativeMatrixData native = nativeData(ldu);
        const auto add = [&](Variant&& variant)
        {
            variant.source.resize(variant.matrix.nCells());
            for (Foam::label row=0; row<variant.matrix.nCells(); ++row)
                variant.source[row] =
                    naturalSource[variant.matrix.newToOld()[row]];
            variants.push_back(std::move(variant));
        };

        const std::vector<Foam::label> comparisonWidths
        {
            768, 1024, 1280, 1536, 1792, 2048, 2560, 3072, 4096,
            6144, 8192
        };
        if (ih1w4WidthComparison)
        {
            for (const Foam::label width : comparisonWidths)
            {
                if (width == 6144 || width == 8192)
                {
                    // The caller omits WD-only widths for other meshes by
                    // selecting a separate width list below.
                    if (benchmarkMeshName != "WD_DamBreak_original") continue;
                }
                Variant fixed;
                fixed.name = "IH1W" + std::to_string(width);
                fixed.width = width;
                fixed.matrix = fwgamg::Matrix::build
                (
                    native, width, &fixed.setup
                );
                add(std::move(fixed));
            }
        }
        else if (ih1w4ExtendedRange)
        {
            // This focused diagnostic builds only the three adaptive-gap
            // variants; comparable fixed-width references are reused from
            // the established series results.
        }
        else if (!ih1w5OneShotExperiment)
        {
            Variant bounded;
            bounded.name = "IH1W1024";
            bounded.width = 1024;
            bounded.matrix = fwgamg::Matrix::build
            (
                native, 1024, &bounded.setup
            );
            add(std::move(bounded));
        }

        struct GapControls
        {
            std::string name;
            Foam::label minWidth, targetWidth, maxWidth;
        };
        std::vector<GapControls> gapConfigurations;
        if (ih1w5OneShotExperiment)
        {
            gapConfigurations =
            {
                {"W4_B", 512, 1024, 2048},
                {"W4_EXT8K", 512, 1024, 8192}
            };
        }
        else if (ih1w4ExtendedRange)
        {
            gapConfigurations =
            {
                {"IH1W4_B", 512, 1024, 2048},
                {"IH1W4_EXT4K", 512, 1024, 4096},
                {"IH1W4_EXT8K", 512, 1024, 8192}
            };
        }
        else
        {
            Foam::label minWidth = 0, maxWidth = 0;
            const std::string selectedW4 = ih1w4WidthComparison
                ? ih1w4WidthComparisonProfile : ih1w5W4Profile;
            if (selectedW4 == "IH1W4_A")
                minWidth = 768, maxWidth = 1536;
            else if (selectedW4 == "IH1W4_B")
                minWidth = 512, maxWidth = 2048;
            else if (selectedW4 == "IH1W4_C")
                minWidth = 1024, maxWidth = 2048;
            else
                throw std::runtime_error("invalid IH1W5 W4 profile");
            gapConfigurations.push_back
            (
                {selectedW4, minWidth, 1024, maxWidth}
            );
        }
        for (const GapControls& controls : gapConfigurations)
        {
            Variant w4;
            w4.name = controls.name;
            w4.minWidth = controls.minWidth;
            w4.targetWidth = controls.targetWidth;
            w4.maxWidth = controls.maxWidth;
            w4.adaptiveGap = true;
            w4.matrix = fwgamg::Matrix::buildAdaptiveGap
            (
                native, controls.minWidth, controls.targetWidth,
                controls.maxWidth, &w4.setup
            );
            add(std::move(w4));
        }

        if (ih1w5OneShotExperiment)
        {
            Variant adaptive;
            adaptive.name = "W5";
            adaptive.minWidth = 512;
            adaptive.targetWidth = 1024;
            adaptive.maxWidth = 8192;
            adaptive.adaptiveGap = true;
            adaptive.oneShotAdaptiveGap = true;
            adaptive.matrix = fwgamg::Matrix::buildOneShotAdaptiveGap
            (
                native, &adaptive.oneShotDiagnostics, &adaptive.setup
            );
            smootherTest::OneShotGapExpansionDiagnostics repeatedDiagnostics;
            const fwgamg::Matrix repeated =
                fwgamg::Matrix::buildOneShotAdaptiveGap
                (
                    native, &repeatedDiagnostics
                );
            adaptive.deterministic =
                repeated.newToOld() == adaptive.matrix.newToOld()
             && repeated.levelStarts() == adaptive.matrix.levelStarts()
             && repeatedDiagnostics.permutationHash
                == adaptive.oneShotDiagnostics.permutationHash;
            const auto& decision = adaptive.oneShotDiagnostics;
            if (!decision.decisionMade || decision.eligibleSamples != 64
             || decision.decisionChunk < 0
             || decision.switchChunk != decision.decisionChunk + 1
             || decision.decisionChunk
                >= static_cast<Foam::label>(decision.chunks.size()))
                throw std::runtime_error
                (
                    "W5 did not make its decision after exactly 64 eligible chunks"
                );
            const auto& decidingChunk = decision.chunks[decision.decisionChunk];
            if (!decidingChunk.eligible || !decidingChunk.sampled
             || !decidingChunk.decisionAfterChunk
             || decidingChunk.maxWidthBefore != 2048
             || decidingChunk.maxWidthAfter != decision.finalMaxWidth
             || decision.processedCellsAtDecision
                != decidingChunk.processedCellsBefore
                    + decidingChunk.chosenCut)
                throw std::runtime_error
                (
                    "W5 decision/switch timing does not match the 64th chunk"
                );
            if (decision.switchChunk
                < static_cast<Foam::label>(decision.chunks.size())
             && decision.chunks[decision.switchChunk].maxWidthBefore
                != decision.finalMaxWidth)
                throw std::runtime_error
                (
                    "W5 maxWidth change did not begin on the following chunk"
                );
            const auto sampledCount = std::count_if
            (
                decision.chunks.begin(), decision.chunks.end(),
                [](const smootherTest::OneShotGapChunkDiagnostic& chunk)
                {
                    return chunk.sampled;
                }
            );
            const auto sampledUpperCount = std::count_if
            (
                decision.chunks.begin(), decision.chunks.end(),
                [](const smootherTest::OneShotGapChunkDiagnostic& chunk)
                {
                    return chunk.sampled && chunk.upperEdge;
                }
            );
            if (sampledCount != 64
             || sampledUpperCount != decision.upperEdgeCount)
                throw std::runtime_error
                (
                    "W5 sampled chunk trace disagrees with its decision counters"
                );
            const auto baseline = std::find_if
            (
                variants.begin(), variants.end(),
                [](const Variant& candidate)
                {
                    return candidate.name == "W4_B";
                }
            );
            if (baseline == variants.end())
                throw std::runtime_error("W5 requires the W4_B baseline");
            std::uint64_t baselineHash = 1469598103934665603ULL;
            for (const Foam::label cell : baseline->matrix.newToOld())
            {
                std::uint64_t value = static_cast<std::uint64_t>(cell);
                for (unsigned byte=0; byte<sizeof(value); ++byte)
                {
                    baselineHash ^= value & 0xffU;
                    baselineHash *= 1099511628211ULL;
                    value >>= 8;
                }
            }
            adaptive.referencePermutationHash = baselineHash;
            if (!adaptive.oneShotDiagnostics.expanded)
                adaptive.deterministic = adaptive.deterministic
                 && adaptive.matrix.newToOld() == baseline->matrix.newToOld()
                 && adaptive.matrix.levelStarts() == baseline->matrix.levelStarts()
                 && adaptive.oneShotDiagnostics.permutationHash == baselineHash;
            else
                adaptive.deterministic = adaptive.deterministic
                 && adaptive.matrix.newToOld() != baseline->matrix.newToOld();
            add(std::move(adaptive));
        }

        Foam::labelField ownerStarts(ldu.nCells() + 1, 0);
        for (const Foam::label owner : ldu.lowerAddr())
            ++ownerStarts[owner + 1];
        for (Foam::label cell=0; cell<ldu.nCells(); ++cell)
            ownerStarts[cell + 1] += ownerStarts[cell];
        if (!ih1w4WidthComparison && !ih1w4ExtendedRange
         && !ih1w5OneShotExperiment)
            for (const Foam::label divisor : {4, 8})
        {
            Variant adaptive;
            adaptive.name = "IH1W5_Q" + std::to_string(divisor);
            adaptive.matrix = fwgamg::Matrix::buildReadyFractionAdaptiveGap
            (
                native, divisor, &adaptive.diagnostics, &adaptive.setup
            );
            const smootherTest::IndexKahnOrdering repeated =
                smootherTest::makeIndexKahnOrderingReadyFractionAdaptiveGap
                (
                    ldu.nCells(), ownerStarts, ldu.upperAddr(), divisor
                );
            adaptive.deterministic =
                repeated.newToOld == adaptive.matrix.newToOld()
             && repeated.levelStarts == adaptive.matrix.levelStarts();
            add(std::move(adaptive));
        }
    }
};

// Isolated comparison of the original IH1 indexing contract with the W5
// packed-index contract.  The two packed representations are constructed
// sequentially, never held at the same time.
struct W5NaturalPsiProblem
{
    enum class StorageKind { None, PackedPsi, NaturalPsi };

    smootherTest::PolyMeshTopology mesh;
    Foam::lduMatrix fineMatrix;
    gamg::GAMGMatrix ldu;
    Foam::scalarField source;
    smootherTest::WavefrontSchedule naturalSchedule;
    std::unique_ptr<fwgamg::Matrix> packedMatrix;
    Foam::scalarField packedSource;
    StorageKind activeStorage = StorageKind::NaturalPsi;
    double activeSetupMs = 0;
    std::uint64_t permutationHash = 0;

    explicit W5NaturalPsiProblem(const std::string& meshDirectory)
    :
        mesh(smootherTest::PolyMeshReader::read(meshDirectory)),
        fineMatrix(harness::makeMatrix(mesh)),
        ldu(gamg::GAMGMatrix::fromLduMatrix(fineMatrix)),
        source(ldu.nCells())
    {
        for (Foam::label cell=0; cell<ldu.nCells(); ++cell)
            source[cell] = 0.75 + std::sin(0.019*cell)
                + 0.2*std::cos(0.071*cell);
        validateAndBuildNaturalSchedule();
    }

    static harness::WavefrontStatistics statistics
    (
        const smootherTest::IndexKahnOrdering& ordering,
        const Foam::label nCells
    )
    {
        if (ordering.levelStarts.empty() || ordering.levelStarts.front() != 0
         || ordering.levelStarts.back() != nCells
         || ordering.newToOld.size() != static_cast<std::size_t>(nCells))
            throw std::runtime_error("invalid W5 ordering for natural packing");
        harness::WavefrontStatistics result;
        result.levels.assign(nCells, -1);
        for (std::size_t chunk=0; chunk+1<ordering.levelStarts.size(); ++chunk)
        {
            const Foam::label begin = ordering.levelStarts[chunk];
            const Foam::label end = ordering.levelStarts[chunk + 1];
            if (end <= begin)
                throw std::runtime_error("empty W5 chunk in natural packing");
            result.widths.push_back(static_cast<std::size_t>(end - begin));
            for (Foam::label row=begin; row<end; ++row)
            {
                const Foam::label cell = ordering.newToOld[row];
                if (cell < 0 || cell >= nCells || result.levels[cell] != -1)
                    throw std::runtime_error("W5 ordering is not a bijection");
                result.levels[cell] = static_cast<Foam::label>(chunk);
            }
        }
        return result;
    }

    void validateAndBuildNaturalSchedule()
    {
        const fwgamg::NativeMatrixData native = nativeData(ldu);
        fwgamg::LevelSetupTiming packedSetup;
        fwgamg::Matrix packed = fwgamg::Matrix::buildOneShotAdaptiveGap
        (
            native, nullptr, &packedSetup
        );
        permutationHash = hashLabels(packed.newToOld());
        const auto packedRowsHash = hashVector
        (
            std::uint64_t(1469598103934665603ull), packed.rowStarts()
        );
        const auto packedCoeffsHash = hashVector
        (
            std::uint64_t(1469598103934665603ull), packed.coeffs()
        );
        const auto packedDiagHash = hashVector
        (
            std::uint64_t(1469598103934665603ull), packed.diag()
        );
        std::uint64_t packedNaturalColsHash = 1469598103934665603ull;
        for (const Foam::label column : packed.cols())
        {
            const Foam::label naturalColumn = packed.newToOld()[column];
            packedNaturalColsHash = hashOne
            (
                packedNaturalColsHash, &naturalColumn,
                sizeof(naturalColumn)
            );
        }

        Foam::scalarField packedSource(ldu.nCells());
        Foam::scalarField packedInitial(ldu.nCells());
        for (Foam::label row=0; row<ldu.nCells(); ++row)
        {
            const Foam::label cell = packed.newToOld()[row];
            packedSource[row] = source[cell];
            packedInitial[row] = 0.125 + std::sin(0.031*cell)
                - 0.05*std::cos(0.017*cell);
        }
        for (const Foam::label sweeps : {1, 4})
        {
            Foam::scalarField packedPsi = packedInitial;
            packed.smooth(packedPsi, packedSource, sweeps, false);
            Foam::scalarField packedNatural(ldu.nCells());
            for (Foam::label row=0; row<ldu.nCells(); ++row)
                packedNatural[packed.newToOld()[row]] = packedPsi[row];
            if (sweeps == 1) packedOneSweep = std::move(packedNatural);
            else packedMultiSweep = std::move(packedNatural);
        }
        packed = fwgamg::Matrix{};

        const auto naturalSetupBegin = std::chrono::steady_clock::now();
        Foam::labelField ownerStarts(ldu.ownerStartAddr());
        const smootherTest::IndexKahnOrdering ordering =
            smootherTest::makeIndexKahnOrderingOneShotAdaptiveGap
            (
                ldu.nCells(), ownerStarts, ldu.upperAddr(), nullptr
            );
        if (hashLabels(ordering.newToOld) != permutationHash)
            throw std::runtime_error("W5 permutation changed between representations");
        const harness::WavefrontStatistics stats = statistics
        (
            ordering, ldu.nCells()
        );
        if (!harness::validateDependencies(mesh, stats))
            throw std::runtime_error("W5 natural schedule is not legal Kahn ordering");
        naturalSchedule = harness::makeWavefrontSchedule
        (
            mesh, fineMatrix, stats
        );
        if (naturalSchedule.waveCells != ordering.newToOld)
            throw std::runtime_error("natural WavefrontSchedule changed W5 row order");
        if (hashVector(std::uint64_t(1469598103934665603ull),
                          naturalSchedule.rowStarts) != packedRowsHash
         || hashVector(std::uint64_t(1469598103934665603ull),
                          naturalSchedule.coeffs) != packedCoeffsHash
         || hashVector(std::uint64_t(1469598103934665603ull),
                          naturalSchedule.diag) != packedDiagHash)
            throw std::runtime_error("W5 natural packing differs from W5 packed arrays");
        if (hashVector(std::uint64_t(1469598103934665603ull),
                          naturalSchedule.cols) != packedNaturalColsHash)
            throw std::runtime_error("W5 natural columns do not map from packed columns");
        for (const Foam::label sweeps : {1, 4})
        {
            Foam::scalarField initial(ldu.nCells());
            for (Foam::label cell=0; cell<ldu.nCells(); ++cell)
                initial[cell] = 0.125 + std::sin(0.031*cell)
                    - 0.05*std::cos(0.017*cell);
            smootherTest::serialGatherSmooth
            (
                initial, source, naturalSchedule, sweeps
            );
            if (sweeps == 1) naturalOneSweep = std::move(initial);
            else naturalMultiSweep = std::move(initial);
        }
        if (!bitwiseEqual(packedOneSweep, naturalOneSweep)
         || !bitwiseEqual(packedMultiSweep, naturalMultiSweep))
            throw std::runtime_error("W5 packed/natural psi results are not bitwise equal");

        Foam::scalarField gsOneSweep(ldu.nCells());
        Foam::scalarField gsMultiSweep(ldu.nCells());
        for (Foam::label cell=0; cell<ldu.nCells(); ++cell)
            gsOneSweep[cell] = gsMultiSweep[cell] =
                0.125 + std::sin(0.031*cell) - 0.05*std::cos(0.017*cell);
        gamg::gaussSeidelSmooth(gsOneSweep, ldu, source, 1);
        gamg::gaussSeidelSmooth(gsMultiSweep, ldu, source, 4);
        if (!bitwiseEqual(gsOneSweep, naturalOneSweep)
         || !bitwiseEqual(gsMultiSweep, naturalMultiSweep))
            throw std::runtime_error("GS-natural-psi/W5-natural-psi exactness failed");
        activeStorage = StorageKind::NaturalPsi;
        activeSetupMs = std::chrono::duration<double, std::milli>
        (
            std::chrono::steady_clock::now() - naturalSetupBegin
        ).count();
        std::cout << "W5_NATURAL_PSI_VALIDATION mesh=" << benchmarkMeshName
            << " cells=" << ldu.nCells() << " faces=" << ldu.nFaces()
            << " permutationHash=" << permutationHash
            << " representationArrays=PASS contributionOrder=PASS"
            << " oneSweepBitwise=PASS multiSweepBitwise=PASS"
            << " legalKahn=PASS setupMs=" << activeSetupMs << '\n';
    }

    static bool bitwiseEqual
    (
        const Foam::scalarField& left,
        const Foam::scalarField& right
    )
    {
        return left.size() == right.size()
            && std::memcmp(left.data(), right.data(),
                           left.size()*sizeof(Foam::scalar)) == 0;
    }

    double ensure(const StorageKind kind)
    {
        packedMatrix.reset();
        naturalSchedule = smootherTest::WavefrontSchedule{};
        packedSource.clear();
        if (kind == StorageKind::None)
        {
            activeStorage = kind;
            activeSetupMs = 0;
            return activeSetupMs;
        }
        const auto begin = std::chrono::steady_clock::now();
        if (kind == StorageKind::PackedPsi)
        {
            packedMatrix = std::make_unique<fwgamg::Matrix>
            (
                fwgamg::Matrix::buildOneShotAdaptiveGap
                (
                    nativeData(ldu)
                )
            );
            packedSource.resize(ldu.nCells());
            for (Foam::label row=0; row<ldu.nCells(); ++row)
                packedSource[row] = source[packedMatrix->newToOld()[row]];
            if (explicitHugePages)
            {
                adviseAndCollapseHugePages("W5-packed.rowStarts",
                    packedMatrix->rowStarts());
                adviseAndCollapseHugePages("W5-packed.cols",
                    packedMatrix->cols());
                adviseAndCollapseHugePages("W5-packed.coeffs",
                    packedMatrix->coeffs());
                adviseAndCollapseHugePages("W5-packed.diag",
                    packedMatrix->diag());
                adviseAndCollapseHugePages("W5-packed.source", packedSource);
            }
        }
        else
        {
            Foam::labelField ownerStarts(ldu.ownerStartAddr());
            const auto ordering =
                smootherTest::makeIndexKahnOrderingOneShotAdaptiveGap
                (
                    ldu.nCells(), ownerStarts, ldu.upperAddr(), nullptr
                );
            const auto stats = statistics(ordering, ldu.nCells());
            naturalSchedule = harness::makeWavefrontSchedule
            (
                mesh, fineMatrix, stats
            );
            if (explicitHugePages)
            {
                adviseAndCollapseHugePages("W5-natural.rowStarts",
                    naturalSchedule.rowStarts);
                adviseAndCollapseHugePages("W5-natural.cols",
                    naturalSchedule.cols);
                adviseAndCollapseHugePages("W5-natural.coeffs",
                    naturalSchedule.coeffs);
                adviseAndCollapseHugePages("W5-natural.diag",
                    naturalSchedule.diag);
            }
        }
        activeSetupMs = std::chrono::duration<double, std::milli>
        (
            std::chrono::steady_clock::now() - begin
        ).count();
        activeStorage = kind;
        return activeSetupMs;
    }

private:
    template<class Container>
    static std::uint64_t hashVector(std::uint64_t hash, const Container& values)
    {
        const auto* const bytes = reinterpret_cast<const unsigned char*>(values.data());
        for (std::size_t index=0; index<values.size()*sizeof(typename Container::value_type); ++index)
        {
            hash ^= bytes[index];
            hash *= 1099511628211ull;
        }
        return hash;
    }

    static std::uint64_t hashOne
    (
        std::uint64_t hash, const void* const value, const std::size_t size
    )
    {
        const auto* const bytes = static_cast<const unsigned char*>(value);
        for (std::size_t index=0; index<size; ++index)
        {
            hash ^= bytes[index];
            hash *= 1099511628211ull;
        }
        return hash;
    }

    Foam::scalarField packedOneSweep, packedMultiSweep;
    Foam::scalarField naturalOneSweep, naturalMultiSweep;
};

// Natural-psi progression experiment.  Each ordering is packed directly from
// the original LDU rows by the existing WavefrontSchedule builder: only the
// row order changes; psi/source/cols remain in natural cell indexing.
struct Ih1NaturalProgressionProblem
{
    struct Variant
    {
        std::string name;
        double setupMs = 0;
        std::uint64_t permutationHash = 0;
        std::size_t chunks = 0;
        double meanChunk = 0;
        double p50Chunk = 0;
        double p90Chunk = 0;
    };

    smootherTest::PolyMeshTopology mesh;
    Foam::lduMatrix fineMatrix;
    gamg::GAMGMatrix ldu;
    Foam::scalarField source;
    std::vector<Variant> variants;
    std::vector<smootherTest::WavefrontSchedule> schedules;
    std::unique_ptr<fwgamg::Matrix> packedW5;
    Foam::scalarField packedW5Source;
    Variant packedW5Variant;
    double workspaceAllocationMs = 0;

    explicit Ih1NaturalProgressionProblem(const std::string& meshDirectory)
    :
        mesh(smootherTest::PolyMeshReader::read(meshDirectory)),
        fineMatrix(harness::makeMatrix(mesh)),
        ldu(gamg::GAMGMatrix::fromLduMatrix(fineMatrix)),
        source(ldu.nCells())
    {
        for (Foam::label cell=0; cell<ldu.nCells(); ++cell)
            source[cell] = 0.75 + std::sin(0.019*cell)
                + 0.2*std::cos(0.071*cell);
        const auto workspaceBegin = std::chrono::steady_clock::now();
        ldu.work(ldu.nCells());
        workspaceAllocationMs = 1000.0*std::chrono::duration<double>
        (
            std::chrono::steady_clock::now() - workspaceBegin
        ).count();
        buildAndValidate();
        writeReport();
    }

    static harness::WavefrontStatistics statistics
    (
        const smootherTest::IndexKahnOrdering& ordering,
        const Foam::label nCells
    )
    {
        if (ordering.levelStarts.empty() || ordering.levelStarts.front() != 0
         || ordering.levelStarts.back() != nCells
         || ordering.newToOld.size() != static_cast<std::size_t>(nCells))
            throw std::runtime_error("invalid natural-psi ordering");
        harness::WavefrontStatistics result;
        result.levels.assign(nCells, -1);
        for (std::size_t chunk=0; chunk+1<ordering.levelStarts.size(); ++chunk)
        {
            const Foam::label begin = ordering.levelStarts[chunk];
            const Foam::label end = ordering.levelStarts[chunk + 1];
            if (end <= begin)
                throw std::runtime_error("empty chunk in natural-psi ordering");
            result.widths.push_back(static_cast<std::size_t>(end - begin));
            for (Foam::label row=begin; row<end; ++row)
            {
                const Foam::label cell = ordering.newToOld[row];
                if (cell < 0 || cell >= nCells || result.levels[cell] != -1)
                    throw std::runtime_error("natural-psi order is not a bijection");
                result.levels[cell] = static_cast<Foam::label>(chunk);
            }
        }
        return result;
    }

    harness::WavefrontStatistics makeStatistics(const std::string& name) const
    {
        Foam::labelField ownerStarts(ldu.ownerStartAddr());
        const Foam::labelField& upper = ldu.upperAddr();
        if (name == "Original_IH1")
            return harness::constructMinimalWavefronts(mesh);
        if (name == "IH1W1024")
            return statistics(smootherTest::makeIndexKahnOrdering
                (ldu.nCells(), ownerStarts, upper, 1024), ldu.nCells());
        if (name == "IH1U")
            return statistics(smootherTest::makeIndexKahnOrderingUnbounded
                (ldu.nCells(), ownerStarts, upper), ldu.nCells());
        if (name == "IH1S1024")
            return statistics(smootherTest::makeIndexKahnOrderingSliced
                (ldu.nCells(), ownerStarts, upper, 1024), ldu.nCells());
        if (name == "IH1C1024")
            return statistics(smootherTest::makeIndexKahnOrderingContinuing
                (ldu.nCells(), ownerStarts, upper, 1024), ldu.nCells());
        if (name == "IH1W2_1024")
            return statistics(smootherTest::makeIndexKahnOrderingOriented
                (ldu.nCells(), ownerStarts, upper, 1024), ldu.nCells());
        if (name == "IH1W3_W1024_S128")
            return statistics(smootherTest::makeIndexKahnOrderingSlidingWindow
                (ldu.nCells(), ownerStarts, upper, 1024, 128), ldu.nCells());
        if (name == "IH1W4_B")
            return statistics(smootherTest::makeIndexKahnOrderingAdaptiveGap
                (ldu.nCells(), ownerStarts, upper, 512, 1024, 2048), ldu.nCells());
        if (name == "IH1W5_oneshot")
            return statistics(smootherTest::makeIndexKahnOrderingOneShotAdaptiveGap
                (ldu.nCells(), ownerStarts, upper, nullptr), ldu.nCells());
        throw std::runtime_error("unknown natural-psi variant: " + name);
    }

    Variant build
    (
        const std::string& name,
        smootherTest::WavefrontSchedule& schedule
    ) const
    {
        const auto begin = std::chrono::steady_clock::now();
        const harness::WavefrontStatistics stats = makeStatistics(name);
        if (!harness::validateDependencies(mesh, stats))
            throw std::runtime_error(name + " is not a legal dependency schedule");
        schedule = harness::makeWavefrontSchedule(mesh, fineMatrix, stats);
        Variant variant;
        variant.name = name;
        variant.setupMs = std::chrono::duration<double, std::milli>
        (
            std::chrono::steady_clock::now() - begin
        ).count();
        variant.permutationHash = hashLabels(schedule.waveCells);
        variant.chunks = stats.widths.size();
        variant.meanChunk = double(ldu.nCells())/variant.chunks;
        std::vector<std::size_t> sizes = stats.widths;
        std::sort(sizes.begin(), sizes.end());
        const auto percentile = [&sizes](double p)
        {
            return double(sizes[std::min
            (
                sizes.size()-1,
                static_cast<std::size_t>(std::ceil(p*sizes.size())-1)
            )]);
        };
        const std::size_t middle = sizes.size()/2;
        variant.p50Chunk = sizes.size()%2 ? double(sizes[middle])
            : 0.5*double(sizes[middle-1] + sizes[middle]);
        variant.p90Chunk = percentile(0.90);
        return variant;
    }

    void validateCandidate
    (
        const Variant& variant,
        const smootherTest::WavefrontSchedule& candidate,
        const smootherTest::WavefrontSchedule& reference,
        const Foam::scalarField& gsOne,
        const Foam::scalarField& gsFour
    ) const
    {
        if (candidate.waveCells.size() != static_cast<std::size_t>(ldu.nCells()))
            throw std::runtime_error("schedule has incomplete permutation");
        std::vector<unsigned char> seen(ldu.nCells(), 0);
        for (const Foam::label cell : candidate.waveCells)
            if (cell < 0 || cell >= ldu.nCells() || seen[cell]++)
                throw std::runtime_error("schedule permutation is invalid");
        std::vector<Foam::label> referenceRow(reference.waveCells.size(), -1);
        for (Foam::label row=0; row<ldu.nCells(); ++row)
            referenceRow[reference.waveCells[row]] = row;
        for (Foam::label row=0; row<ldu.nCells(); ++row)
        {
            const Foam::label cell = candidate.waveCells[row];
            const Foam::label refRow = referenceRow[cell];
            const Foam::label cb = candidate.rowStarts[row];
            const Foam::label ce = candidate.rowStarts[row+1];
            const Foam::label rb = reference.rowStarts[refRow];
            const Foam::label re = reference.rowStarts[refRow+1];
            if (candidate.diag[row] != reference.diag[refRow] || ce-cb != re-rb)
                throw std::runtime_error
                    (variant.name + " natural row packing differs");
            for (Foam::label offset=0; offset<ce-cb; ++offset)
                if (candidate.cols[cb+offset] != reference.cols[rb+offset]
                 || candidate.coeffs[cb+offset] != reference.coeffs[rb+offset])
                    throw std::runtime_error
                        (variant.name + " changed contribution order for natural row");
        }
        for (const Foam::label sweeps : {1, 4})
        {
            Foam::scalarField psi(ldu.nCells());
            for (Foam::label cell=0; cell<ldu.nCells(); ++cell)
                psi[cell] = 0.125 + std::sin(0.031*cell)
                    - 0.05*std::cos(0.017*cell);
            smootherTest::serialGatherSmooth(psi, source, candidate, sweeps);
            const Foam::scalarField& expected = sweeps == 1 ? gsOne : gsFour;
            if (std::memcmp(psi.data(), expected.data(),
                            psi.size()*sizeof(Foam::scalar)) != 0)
                throw std::runtime_error
                    (variant.name + " failed bitwise GS equality at "
                     + std::to_string(sweeps) + " sweeps");
        }
        std::cout << "IH1_NATURAL_VARIANT mesh=" << benchmarkMeshName
            << " variant=" << variant.name << " permutationHash="
            << variant.permutationHash << " chunks=" << variant.chunks
            << " meanChunk=" << variant.meanChunk << " p50Chunk="
            << variant.p50Chunk << " p90Chunk=" << variant.p90Chunk
            << " setupMs=" << variant.setupMs
            << " legalPermutation=PASS deterministicPermutation=PASS"
            << " contributionOrder=PASS"
            << " bitwise1=PASS bitwise4=PASS\n";
    }

    void validateBPrimeCandidate
    (
        const Variant& variant,
        const smootherTest::WavefrontSchedule& candidate,
        const Foam::scalarField& gsOne,
        const Foam::scalarField& gsFour
    ) const
    {
        const auto& ownerStarts = fineMatrix.lduAddr().ownerStartAddr();
        const auto& upperAddr = fineMatrix.lduAddr().upperAddr();
        for (Foam::label row=0; row<ldu.nCells(); ++row)
        {
            const Foam::label cell = candidate.waveCells[row];
            const Foam::label outgoingBegin = candidate.rowStarts[row]
                + candidate.incomingCounts[row];
            const Foam::label outgoingCount = candidate.rowStarts[row + 1]
                - outgoingBegin;
            if (outgoingCount != ownerStarts[cell + 1] - ownerStarts[cell])
                throw std::runtime_error("IH1BPR packed outgoing count mismatch");
            for (Foam::label offset=0; offset<outgoingCount; ++offset)
            {
                const Foam::label p = outgoingBegin + offset;
                const Foam::label face = ownerStarts[cell] + offset;
                const Foam::label dstRow = candidate.localCols[p];
                if (candidate.cols[p] != upperAddr[face]
                 || dstRow <= row
                 || candidate.waveCells[dstRow] != upperAddr[face])
                    throw std::runtime_error
                        ("IH1BPR scatter is not a future-row owner-face mapping");
            }
        }

        double maxAbsVsGs = 0.0, maxRelVsGs = 0.0;
        double maxAbsVsIh1 = 0.0, maxRelVsIh1 = 0.0;
        bool bitwiseOneVsGs = true, bitwiseFourVsGs = true;
        for (const Foam::label sweeps : {1, 4})
        {
            Foam::scalarField bpr(ldu.nCells());
            Foam::scalarField gathered(ldu.nCells());
            for (Foam::label cell=0; cell<ldu.nCells(); ++cell)
            {
                const Foam::scalar initial = 0.125 + std::sin(0.031*cell)
                    - 0.05*std::cos(0.017*cell);
                bpr[cell] = gathered[cell] = initial;
            }
            std::vector<Foam::scalar> workspace(ldu.nCells(), 0.0);
            smootherTest::serialBPrimeSmooth
                (bpr, source, candidate, fineMatrix, workspace, sweeps);
            smootherTest::serialGatherSmooth(gathered, source, candidate, sweeps);
            const Foam::scalarField& gs = sweeps == 1 ? gsOne : gsFour;
            const bool bitwiseGs = std::memcmp
                (bpr.data(), gs.data(), bpr.size()*sizeof(Foam::scalar)) == 0;
            if (sweeps == 1) bitwiseOneVsGs = bitwiseGs;
            else bitwiseFourVsGs = bitwiseGs;
            for (Foam::label cell=0; cell<ldu.nCells(); ++cell)
            {
                const double absGs = std::abs(double(bpr[cell] - gs[cell]));
                const double absIh1 = std::abs(double(bpr[cell] - gathered[cell]));
                maxAbsVsGs = std::max(maxAbsVsGs, absGs);
                maxAbsVsIh1 = std::max(maxAbsVsIh1, absIh1);
                maxRelVsGs = std::max(maxRelVsGs,
                    absGs/std::max(std::abs(double(gs[cell])), 1e-300));
                maxRelVsIh1 = std::max(maxRelVsIh1,
                    absIh1/std::max(std::abs(double(gathered[cell])), 1e-300));
            }
            if (std::any_of(workspace.begin(), workspace.end(),
                [](Foam::scalar value) { return value != 0.0; }))
                throw std::runtime_error
                    ("IH1BPR workspace was not cleared by completed sweeps");
        }
        constexpr double tolerance = 1e-12;
        if (maxAbsVsGs > tolerance || maxAbsVsIh1 > tolerance)
            throw std::runtime_error
                ("IH1BPR numerical difference exceeds 1e-12 correctness tolerance");
        std::cout << "IH1BPR_CORRECTNESS mesh=" << benchmarkMeshName
            << " variant=" << variant.name
            << " reference=GS_and_IH1 maxAbsVsGS=" << maxAbsVsGs
            << " maxRelVsGS=" << maxRelVsGs
            << " maxAbsVsIH1=" << maxAbsVsIh1
            << " maxRelVsIH1=" << maxRelVsIh1
            << " bitwise1VsGS=" << (bitwiseOneVsGs ? "PASS" : "DIFF")
            << " bitwise4VsGS=" << (bitwiseFourVsGs ? "PASS" : "DIFF")
            << " futureScatter=PASS workspaceClearedAcrossSweeps=PASS\n";
    }

    void buildAndValidate()
    {
        const std::vector<std::string> names = w5PackedVsGsBenchmark
            ? std::vector<std::string>{"IH1W5_oneshot"}
            : (ih1BprFocusedBenchmark || ih1RpFocusedBenchmark)
                ? std::vector<std::string>{"Original_IH1"}
                : std::vector<std::string>
                    {"Original_IH1", "IH1W1024", "IH1W4_B", "IH1W5_oneshot"};
        const auto referenceStats = makeStatistics("Original_IH1");
        const auto reference = harness::makeWavefrontSchedule
            (mesh, fineMatrix, referenceStats);
        Foam::scalarField gsOne(ldu.nCells()), gsFour(ldu.nCells());
        for (Foam::label cell=0; cell<ldu.nCells(); ++cell)
            gsOne[cell] = gsFour[cell] = 0.125 + std::sin(0.031*cell)
                - 0.05*std::cos(0.017*cell);
        gamg::gaussSeidelSmooth(gsOne, ldu, source, 1);
        gamg::gaussSeidelSmooth(gsFour, ldu, source, 4);
        for (const std::string& name : names)
        {
            smootherTest::WavefrontSchedule schedule;
            Variant variant = build(name, schedule);
            smootherTest::WavefrontSchedule repeatedSchedule;
            const Variant repeated = build(name, repeatedSchedule);
            if (repeated.permutationHash != variant.permutationHash
             || repeatedSchedule.waveCells != schedule.waveCells
             || repeatedSchedule.levelStarts != schedule.levelStarts)
                throw std::runtime_error(name + " permutation is not deterministic");
            validateCandidate(variant, schedule, reference, gsOne, gsFour);
            if (name == "Original_IH1")
                validateBPrimeCandidate(variant, schedule, gsOne, gsFour);
            if (!ih1NaturalProgressionPermutationDirectory.empty())
                dumpWavefrontSchedulePermutation
                (
                    std::filesystem::path
                    (
                        ih1NaturalProgressionPermutationDirectory
                    )/safeFileName(benchmarkMeshName),
                    variant.name,
                    schedule
                );
            variants.push_back(std::move(variant));
            if (explicitHugePages)
            {
                adviseAndCollapseHugePages("IH1-natural.rowStarts",
                    schedule.rowStarts);
                adviseAndCollapseHugePages("IH1-natural.cols", schedule.cols);
                adviseAndCollapseHugePages("IH1-natural.coeffs",
                    schedule.coeffs);
                adviseAndCollapseHugePages("IH1-natural.diag", schedule.diag);
            }
            schedules.push_back(std::move(schedule));
        }

        if (!ih1NaturalProgressionSkipPacked)
        {
            const auto w5 = std::find_if
            (
                variants.begin(), variants.end(),
                [](const Variant& item) { return item.name == "IH1W5_oneshot"; }
            );
            if (w5 == variants.end())
                throw std::runtime_error("natural W5 schedule is missing");
            const std::size_t w5Index = static_cast<std::size_t>
                (std::distance(variants.begin(), w5));
            const smootherTest::WavefrontSchedule& naturalW5 = schedules[w5Index];

            const auto packedSetupBegin = std::chrono::steady_clock::now();
            packedW5 = std::make_unique<fwgamg::Matrix>
        (
            fwgamg::Matrix::buildOneShotAdaptiveGap(nativeData(ldu))
        );
            packedW5Source.resize(ldu.nCells());
        if (packedW5->newToOld() != naturalW5.waveCells)
            throw std::runtime_error("packed/natural W5 permutation differs");
        if (packedW5->rowStarts().size() != naturalW5.rowStarts.size()
         || packedW5->coeffs().size() != naturalW5.coeffs.size()
         || packedW5->diag().size() != naturalW5.diag.size())
            throw std::runtime_error("packed/natural W5 representation sizes differ");
        for (Foam::label row=0; row<ldu.nCells(); ++row)
        {
            const Foam::label cell = naturalW5.waveCells[row];
            packedW5Source[row] = source[cell];
            if (packedW5->rowStarts()[row] != naturalW5.rowStarts[row]
             || packedW5->diag()[row] != naturalW5.diag[row])
                throw std::runtime_error("packed/natural W5 row metadata differs");
        }
        if (packedW5->rowStarts()[ldu.nCells()] !=
            naturalW5.rowStarts[ldu.nCells()])
            throw std::runtime_error("packed/natural W5 final row offset differs");
        for (std::size_t p=0; p<naturalW5.coeffs.size(); ++p)
            if (packedW5->coeffs()[p] != naturalW5.coeffs[p]
             || packedW5->newToOld()[packedW5->cols()[p]] != naturalW5.cols[p])
                throw std::runtime_error("packed/natural W5 contribution order differs");

        for (const Foam::label sweeps : {1, 4})
        {
            Foam::scalarField packedPsi(ldu.nCells());
            for (Foam::label row=0; row<ldu.nCells(); ++row)
            {
                const Foam::label cell = packedW5->newToOld()[row];
                packedPsi[row] = 0.125 + std::sin(0.031*cell)
                    - 0.05*std::cos(0.017*cell);
            }
            packedW5->smooth(packedPsi, packedW5Source, sweeps, false);
            Foam::scalarField naturalPsi(ldu.nCells());
            for (Foam::label row=0; row<ldu.nCells(); ++row)
                naturalPsi[packedW5->newToOld()[row]] = packedPsi[row];
            const Foam::scalarField& expected = sweeps == 1 ? gsOne : gsFour;
            if (std::memcmp(naturalPsi.data(), expected.data(),
                            naturalPsi.size()*sizeof(Foam::scalar)) != 0)
                throw std::runtime_error("W5-packed-psi failed bitwise GS equality");
        }
        if (explicitHugePages)
        {
            adviseAndCollapseHugePages("W5-packed.rowStarts", packedW5->rowStarts());
            adviseAndCollapseHugePages("W5-packed.cols", packedW5->cols());
            adviseAndCollapseHugePages("W5-packed.coeffs", packedW5->coeffs());
            adviseAndCollapseHugePages("W5-packed.diag", packedW5->diag());
            adviseAndCollapseHugePages("W5-packed.source", packedW5Source);
        }
        packedW5Variant = *w5;
        packedW5Variant.name = "W5_packed_psi";
        packedW5Variant.setupMs = std::chrono::duration<double, std::milli>
        (
            std::chrono::steady_clock::now() - packedSetupBegin
        ).count();
            std::cout << "IH1_NATURAL_PACKED mesh=" << benchmarkMeshName
            << " permutationHash=" << packedW5Variant.permutationHash
            << " setupMs=" << packedW5Variant.setupMs
            << " legalKahn=PASS contributionOrder=PASS"
                << " bitwise1=PASS bitwise4=PASS\n";
        }
    }

    void writeReport() const
    {
        if (ih1NaturalProgressionReportPath.empty()) return;
        const std::filesystem::path path(ih1NaturalProgressionReportPath);
        if (path.has_parent_path())
            std::filesystem::create_directories(path.parent_path());
        std::ofstream output(path);
        if (!output) throw std::runtime_error("cannot open natural-psi report");
        output << "variant,permutation_hash,chunks,mean_chunk,p50_chunk,p90_chunk,setup_ms\n";
        for (const Variant& variant : variants)
            output << variant.name << ',' << variant.permutationHash << ','
                << variant.chunks << ',' << variant.meanChunk << ','
                << variant.p50Chunk << ',' << variant.p90Chunk << ','
                << variant.setupMs << '\n';
        if (packedW5)
            output << packedW5Variant.name << ','
                << packedW5Variant.permutationHash << ','
                << packedW5Variant.chunks << ',' << packedW5Variant.meanChunk << ','
                << packedW5Variant.p50Chunk << ',' << packedW5Variant.p90Chunk << ','
                << packedW5Variant.setupMs << '\n';
    }
};

void runGsIh1WorkspaceRevalidation
(
    const Ih1NaturalProgressionProblem& problem
)
{
    if ((!ih1RpPreflightOnly && gsIh1WorkspaceRepetitions < 7)
     || (ih1RpPreflightOnly && gsIh1WorkspaceRepetitions != 0))
        throw std::runtime_error("workspace revalidation requires >=7 repetitions");
    if (!ih1RpPreflightOnly && gsIh1WorkspaceOutputPath.empty())
        throw std::runtime_error("workspace revalidation output path is required");
    const std::filesystem::path outputPath(gsIh1WorkspaceOutputPath);
    if (!ih1RpPreflightOnly)
    {
        if (outputPath.has_parent_path())
            std::filesystem::create_directories(outputPath.parent_path());
        if (std::filesystem::exists(outputPath))
            throw std::runtime_error("refusing to overwrite workspace revalidation output");
    }

    const Foam::label nCells = problem.ldu.nCells();
    const Foam::label measuredSweeps = gsIh1WorkspaceTotalSweeps;
    constexpr Foam::label warmupSweeps = 4;
    const Foam::label sweepsPerCall = gsIh1WorkspaceSweepsPerCall;
    if (measuredSweeps <= 0 || sweepsPerCall <= 0
     || measuredSweeps % sweepsPerCall != 0
     || warmupSweeps % sweepsPerCall != 0)
        throw std::runtime_error(
            "workspace revalidation sweep counts must divide warmup and sample totals"
        );
    const Foam::label measuredCalls = measuredSweeps/sweepsPerCall;
    const Foam::label warmupCalls = warmupSweeps/sweepsPerCall;
    struct Arm
    {
        std::string name;
        Foam::scalarField psi;
        std::function<void(Foam::scalarField&, Foam::label)> smooth;
        std::shared_ptr<std::vector<Foam::scalar>> bPrime;
        std::shared_ptr<Foam::scalarField> reorderedPsi;
        bool packedPsi = false;
        double setupMs = 0;
        std::size_t workspaceBytes = 0;
        std::uint64_t permutationHash = 0;
        std::size_t chunks = 1;
        double meanChunk = 0;
        double p50Chunk = 0;
        double p90Chunk = 0;
    };
    std::vector<Arm> arms;
    const auto preflightBegin = std::chrono::steady_clock::now();
    arms.reserve(w5PackedVsGsBenchmark ? 3 : 7);
    const auto addGs = [&](const std::string& name, bool local)
    {
        Arm arm;
        arm.name = name;
        arm.psi.resize(nCells);
        arm.setupMs = local ? 0.0 : problem.workspaceAllocationMs;
        arm.meanChunk = nCells;
        arm.smooth = [&problem, local]
        (Foam::scalarField& psi, Foam::label nSweeps)
        {
            if (local)
                gamg::gaussSeidelSmoothLocalWorkspace
                    (psi, problem.ldu, problem.source, nSweeps);
            else
                gamg::gaussSeidelSmooth
                    (psi, problem.ldu, problem.source, nSweeps);
        };
        arms.push_back(std::move(arm));
    };
    if (!ih1BprFocusedBenchmark)
    {
        addGs("GS_matrix_workspace", false);
        if (!ih1RpFocusedBenchmark && !w5PackedVsGsBenchmark)
            addGs("GS_local_allocation_diagnostic", true);
    }
    for (std::size_t index=0; index<problem.variants.size(); ++index)
    {
        const auto& variant = problem.variants[index];
        if (w5PackedVsGsBenchmark && variant.name != "IH1W5_oneshot")
            continue;
        const auto* const schedule = &problem.schedules[index];
        Arm arm;
        arm.name = variant.name + "_natural_psi";
        arm.psi.resize(nCells);
        arm.setupMs = variant.setupMs;
        arm.permutationHash = variant.permutationHash;
        arm.chunks = variant.chunks;
        arm.meanChunk = variant.meanChunk;
        arm.p50Chunk = variant.p50Chunk;
        arm.p90Chunk = variant.p90Chunk;
        arm.smooth = [&problem, schedule]
        (Foam::scalarField& psi, Foam::label nSweeps)
        {
            smootherTest::serialGatherSmooth
                (psi, problem.source, *schedule, nSweeps);
        };
        arms.push_back(std::move(arm));
    }
    if (w5PackedVsGsBenchmark)
    {
        if (!problem.packedW5)
            throw std::runtime_error("W5 packed representation is unavailable");
        Arm arm;
        arm.name = "W5_packed_psi";
        arm.psi.resize(nCells);
        arm.packedPsi = true;
        arm.setupMs = problem.packedW5Variant.setupMs;
        arm.permutationHash = problem.packedW5Variant.permutationHash;
        arm.chunks = problem.packedW5Variant.chunks;
        arm.meanChunk = problem.packedW5Variant.meanChunk;
        arm.p50Chunk = problem.packedW5Variant.p50Chunk;
        arm.p90Chunk = problem.packedW5Variant.p90Chunk;
        arm.smooth = [&problem]
        (Foam::scalarField& psi, Foam::label nSweeps)
        {
            problem.packedW5->smooth
                (psi, problem.packedW5Source, nSweeps, false);
        };
        arms.push_back(std::move(arm));
    }
    if (!ih1RpFocusedBenchmark && !w5PackedVsGsBenchmark)
    {
        const auto setupBegin = std::chrono::steady_clock::now();
        auto workspace = std::make_shared<std::vector<Foam::scalar>>
            (nCells, 0.0);
        const double workspaceSetupMs = 1000.0*
            std::chrono::duration<double>
                (std::chrono::steady_clock::now() - setupBegin).count();
        const auto& variant = problem.variants.front();
        const auto* const schedule = &problem.schedules.front();
        Arm arm;
        arm.name = "IH1BPR_natural_psi";
        arm.psi.resize(nCells);
        arm.bPrime = workspace;
        // Original-IH1's packed schedule is shared; report only IH1BPR's
        // incremental row-workspace allocation/setup here.
        arm.setupMs = workspaceSetupMs;
        arm.workspaceBytes = workspace->size()*sizeof(Foam::scalar);
        arm.permutationHash = variant.permutationHash;
        arm.chunks = variant.chunks;
        arm.meanChunk = variant.meanChunk;
        arm.p50Chunk = variant.p50Chunk;
        arm.p90Chunk = variant.p90Chunk;
        arm.smooth = [&problem, schedule, workspace]
        (Foam::scalarField& psi, Foam::label nSweeps)
        {
            smootherTest::serialBPrimeSmooth
                (psi, problem.source, *schedule, problem.fineMatrix,
                 *workspace, nSweeps);
        };
        arms.push_back(std::move(arm));
    }
    if (ih1RpFocusedBenchmark)
    {
        const auto setupBegin = std::chrono::steady_clock::now();
        auto reorderedPsi = std::make_shared<Foam::scalarField>(nCells, 0.0);
        const double workspaceSetupMs = 1000.0*
            std::chrono::duration<double>
                (std::chrono::steady_clock::now() - setupBegin).count();
        const auto& variant = problem.variants.front();
        const auto* const schedule = &problem.schedules.front();
        Arm arm;
        arm.name = "IH1RP_natural_psi";
        arm.psi.resize(nCells);
        arm.reorderedPsi = reorderedPsi;
        arm.setupMs = workspaceSetupMs;
        arm.workspaceBytes = reorderedPsi->size()*sizeof(Foam::scalar);
        arm.permutationHash = variant.permutationHash;
        arm.chunks = variant.chunks;
        arm.meanChunk = variant.meanChunk;
        arm.p50Chunk = variant.p50Chunk;
        arm.p90Chunk = variant.p90Chunk;
        arm.smooth = [&problem, schedule, reorderedPsi]
        (Foam::scalarField& psi, Foam::label nSweeps)
        {
            smootherTest::serialReorderedPsiSmooth
                (psi, *reorderedPsi, problem.source, *schedule, nSweeps);
        };
        arms.push_back(std::move(arm));

        // Validate a complete smoother call from a deliberately stale packed
        // workspace, then validate continuous multi-call evolution for both
        // requested sweep granularities.  Every comparison is in natural psi
        // numbering and bitwise against the corrected matrix-workspace GS.
        Foam::scalarField initial(nCells), expected(nCells), actual(nCells);
        for (Foam::label cell=0; cell<nCells; ++cell)
            initial[cell] = 0.125 + std::sin(0.031*cell)
                - 0.05*std::cos(0.017*cell);
        double maximumError = 0.0;
        const auto validateNaturalResult = [&](const std::string& context)
        {
            const double error = harness::maxAbsDifference(expected, actual);
            maximumError = std::max(maximumError, error);
            if (error > 1e-12)
                throw std::runtime_error
                    ("IH1RP natural-psi equivalence failed at " + context
                     + ": maxAbs=" + std::to_string(error));
        };
        for (const Foam::label callSweeps : {2, 4})
        {
            expected = initial;
            actual = initial;
            std::fill(reorderedPsi->begin(), reorderedPsi->end(),
                std::numeric_limits<Foam::scalar>::quiet_NaN());
            gamg::gaussSeidelSmooth
                (expected, problem.ldu, problem.source, callSweeps);
            smootherTest::serialReorderedPsiSmooth
                (actual, *reorderedPsi, problem.source, *schedule, callSweeps);
            validateNaturalResult
                ("single call, " + std::to_string(callSweeps) + " sweeps");
            if (!std::all_of(reorderedPsi->begin(), reorderedPsi->end(),
                [](Foam::scalar value) { return std::isfinite(value); }))
                throw std::runtime_error
                    ("IH1RP left stale/nonfinite reorderedPsi values");

            expected = initial;
            actual = initial;
            std::fill(reorderedPsi->begin(), reorderedPsi->end(),
                std::numeric_limits<Foam::scalar>::quiet_NaN());
            for (Foam::label call=0; call<128/callSweeps; ++call)
            {
                gamg::gaussSeidelSmooth
                    (expected, problem.ldu, problem.source, callSweeps);
                smootherTest::serialReorderedPsiSmooth
                    (actual, *reorderedPsi, problem.source, *schedule,
                     callSweeps);
                validateNaturalResult
                    ("continuous " + std::to_string(callSweeps)
                     + " sweeps/call, call " + std::to_string(call+1));
                if (!std::all_of(reorderedPsi->begin(), reorderedPsi->end(),
                    [](Foam::scalar value) { return std::isfinite(value); }))
                    throw std::runtime_error
                        ("IH1RP produced nonfinite/stale reorderedPsi values");
            }
        }
        std::cout << "IH1RP_CORRECTNESS mesh=" << benchmarkMeshName
            << " scheduleHash=" << variant.permutationHash
            << " oneCall2=PASS oneCall4=PASS"
            << " continuous128Sweeps2=PASS"
            << " continuous128Sweeps4=PASS"
            << " maxAbsVsGS=" << maximumError
            << " naturalPsi=PASS staleWorkspace=PASS\n";
    }
    const std::size_t expectedArms = w5PackedVsGsBenchmark ? 3
        : ih1BprFocusedBenchmark ? 2
        : ih1RpFocusedBenchmark ? 3 : 7;
    if (arms.size() != expectedArms)
        throw std::runtime_error("unexpected natural-psi revalidation arm count");

    for (Arm& arm : arms)
    {
        if (explicitHugePages)
            adviseAndCollapseHugePages("workspaceRevalidation." + arm.name,
                                       arm.psi, false);
        if (explicitHugePages && arm.bPrime)
            adviseAndCollapseHugePages("workspaceRevalidation.IH1BPR.bPrime",
                                       *arm.bPrime, false);
        if (explicitHugePages && ih1RpFocusedBenchmark
         && arm.reorderedPsi)
            adviseAndCollapseHugePages("workspaceRevalidation.IH1RP.psi",
                                       *arm.reorderedPsi, false);
    }

    // Explicitly verify the diagnostic legacy implementation against the
    // persistent-workspace implementation without changing GS arithmetic.
    Foam::scalarField gsOne(nCells, 0.0), localOne(nCells, 0.0);
    Foam::scalarField gsFour(nCells, 0.0), localFour(nCells, 0.0);
    gamg::gaussSeidelSmooth(gsOne, problem.ldu, problem.source, 1);
    gamg::gaussSeidelSmoothLocalWorkspace
        (localOne, problem.ldu, problem.source, 1);
    gamg::gaussSeidelSmooth(gsFour, problem.ldu, problem.source, 4);
    gamg::gaussSeidelSmoothLocalWorkspace
        (localFour, problem.ldu, problem.source, 4);
    if (std::memcmp(gsOne.data(), localOne.data(), nCells*sizeof(Foam::scalar))
     || std::memcmp(gsFour.data(), localFour.data(), nCells*sizeof(Foam::scalar)))
        throw std::runtime_error("matrix/local GS workspace exactness failed");
    if (w5PackedVsGsBenchmark)
    {
        const auto w5 = std::find_if
        (
            problem.variants.begin(), problem.variants.end(),
            [](const Ih1NaturalProgressionProblem::Variant& variant)
            {
                return variant.name == "IH1W5_oneshot";
            }
        );
        if (w5 == problem.variants.end()
         || w5->permutationHash != problem.packedW5Variant.permutationHash)
            throw std::runtime_error("W5 natural/packed permutation hash mismatch");
        const std::size_t w5Index = static_cast<std::size_t>
            (std::distance(problem.variants.begin(), w5));
        const auto& waveCells = problem.schedules.at(w5Index).waveCells;
        if (problem.packedW5->newToOld() != waveCells)
            throw std::runtime_error("W5 natural/packed permutations differ");

        Foam::scalarField initial(nCells), expected(nCells), natural(nCells);
        Foam::scalarField packed(nCells), packedNatural(nCells);
        for (Foam::label cell=0; cell<nCells; ++cell)
            initial[cell] = 0.125 + std::sin(0.031*cell)
                - 0.05*std::cos(0.017*cell);
        for (const Foam::label sweeps : {1, 64})
        {
            expected = initial;
            natural = initial;
            for (Foam::label row=0; row<nCells; ++row)
                packed[row] = initial[waveCells[row]];
            for (Foam::label sweep=0; sweep<sweeps; ++sweep)
            {
                gamg::gaussSeidelSmooth(expected, problem.ldu,
                                        problem.source, 1);
                smootherTest::serialGatherSmooth
                    (natural, problem.source, problem.schedules[w5Index], 1);
                problem.packedW5->smooth
                    (packed, problem.packedW5Source, 1, false);
            }
            for (Foam::label row=0; row<nCells; ++row)
                packedNatural[waveCells[row]] = packed[row];
            if (std::memcmp(expected.data(), natural.data(),
                            nCells*sizeof(Foam::scalar)) != 0
             || std::memcmp(expected.data(), packedNatural.data(),
                            nCells*sizeof(Foam::scalar)) != 0)
                throw std::runtime_error("W5 direct-benchmark preflight failed");
        }
        std::cout << "W5_PACKED_VS_GS_PREFLIGHT mesh=" << benchmarkMeshName
            << " permutationHash=" << w5->permutationHash
            << " oneSweepBitwise=PASS sixtyFourSweepsBitwise=PASS"
            << " naturalPackedPermutation=PASS naturalPsiRestore=PASS\n";
    }
    std::cout << "WORKSPACE_REVALIDATION_PREFLIGHT mesh=" << benchmarkMeshName
        << " cells=" << nCells << " faces=" << problem.ldu.nFaces()
        << " matrixWorkspaceBytes=" << nCells*sizeof(Foam::scalar)
        << " workspaceAllocationMs=" << problem.workspaceAllocationMs
        << " GS1=PASS GS4=PASS naturalPsi=PASS packedPsi=excluded\n";

    const double correctnessPreflightMs = 1000.0*
        std::chrono::duration<double>
            (std::chrono::steady_clock::now() - preflightBegin).count();
    std::cout << "IH1RP_PREFLIGHT_TIMING mesh=" << benchmarkMeshName
        << " elapsedMs=" << correctnessPreflightMs
        << " scope=IH1RP_multi_call_validation_plus_GS_workspace_exactness\n";
    if (ih1RpPreflightOnly)
        return;

    std::ofstream raw(outputPath);
    if (!raw) throw std::runtime_error("cannot create workspace revalidation output");
    raw << "mesh,rep,orderInRep,variant,elapsedMsTotal,msPerSweep,callsPerSample,sweepsPerCall,totalSweeps,minorFaults,majorFaults,setupMs,workspaceBytes,cells,faces,permutationHash,chunks,meanChunk,p50Chunk,p90Chunk\n";
    raw << std::setprecision(12);
    std::mt19937 rng(0x5A17B00Bu ^ static_cast<unsigned>(hashLabels(
        std::vector<Foam::label>{nCells, problem.ldu.nFaces()})));
    const auto initialize = [&](Arm& arm)
    {
        for (Foam::label index=0; index<nCells; ++index)
        {
            const Foam::label cell = arm.packedPsi
                ? problem.packedW5->newToOld()[index] : index;
            arm.psi[index] = 0.125 + std::sin(0.031*cell)
                - 0.05*std::cos(0.017*cell);
        }
    };
    for (Foam::label rep=0; rep<gsIh1WorkspaceRepetitions; ++rep)
    {
        std::vector<std::size_t> order(arms.size());
        std::iota(order.begin(), order.end(), 0);
        std::shuffle(order.begin(), order.end(), rng);
        for (std::size_t orderIndex=0; orderIndex<order.size(); ++orderIndex)
        {
            Arm& arm = arms[order[orderIndex]];
            initialize(arm);
            for (Foam::label warm=0; warm<warmupCalls; ++warm)
                arm.smooth(arm.psi, sweepsPerCall);
            initialize(arm);
            struct rusage before{}, after{};
            if (::getrusage(RUSAGE_SELF, &before) != 0)
                throw std::runtime_error("getrusage before sample failed");
            const auto begin = std::chrono::steady_clock::now();
            for (Foam::label call=0; call<measuredCalls; ++call)
                arm.smooth(arm.psi, sweepsPerCall);
            const auto end = std::chrono::steady_clock::now();
            if (::getrusage(RUSAGE_SELF, &after) != 0)
                throw std::runtime_error("getrusage after sample failed");
            const double elapsedMs = 1000.0*
                std::chrono::duration<double>(end-begin).count();
            const long minor = after.ru_minflt-before.ru_minflt;
            const long major = after.ru_majflt-before.ru_majflt;
            raw << benchmarkMeshName << ',' << rep+1 << ',' << orderIndex+1
                << ',' << arm.name << ',' << elapsedMs << ','
                << elapsedMs/measuredSweeps << ',' << measuredCalls << ','
                << sweepsPerCall << ',' << measuredSweeps << ',' << minor
                << ',' << major << ',' << arm.setupMs << ','
                << arm.workspaceBytes << ',' << nCells << ','
                << problem.ldu.nFaces() << ',' << arm.permutationHash << ','
                << arm.chunks << ',' << arm.meanChunk << ',' << arm.p50Chunk
                << ',' << arm.p90Chunk << '\n';
            raw.flush();
            std::cout << "GS_IH1_REVALIDATION_SAMPLE mesh=" << benchmarkMeshName
                << " rep=" << rep+1 << " order=" << orderIndex+1
                << " variant=" << arm.name << " elapsedMs=" << elapsedMs
                << " msPerSweep=" << elapsedMs/measuredSweeps
                << " calls=" << measuredCalls
                << " sweepsPerCall=" << sweepsPerCall
                << " minorFaults=" << minor << " majorFaults=" << major
                << " setupMs=" << arm.setupMs
                << " workspaceBytes=" << arm.workspaceBytes << '\n';
        }
    }
    std::cout << "GS_IH1_REVALIDATION_DONE mesh=" << benchmarkMeshName
        << " reps=" << gsIh1WorkspaceRepetitions
        << " callsPerSample=" << measuredCalls
        << " sweepsPerCall=" << sweepsPerCall
        << " sweepsPerSample=" << measuredSweeps
        << " rawCsv=" << outputPath.string() << '\n';
}

// Multi-level validation fixture for the unchanged one-shot W5 policy.  It
// deliberately builds only GS, W4_B, W4_EXT8K and W5 per GAMG level.
struct Ih1w5HierarchyProblem
{
    struct Variant
    {
        std::string name;
        fwgamg::Matrix matrix;
        Foam::scalarField source;
        fwgamg::LevelSetupTiming setup;
        smootherTest::OneShotGapExpansionDiagnostics oneShot;
        std::uint64_t permutationHash = 0;
        bool deterministic = true;
    };

    struct Level
    {
        const gamg::GAMGMatrix* ldu = nullptr;
        Foam::scalarField naturalSource;
        std::vector<Variant> variants;
    };

    smootherTest::PolyMeshTopology mesh;
    Foam::lduMatrix fineMatrix;
    gamg::GAMGSolver baseline;
    std::vector<Level> levels;

    explicit Ih1w5HierarchyProblem(const std::string& meshDirectory)
    :
        mesh(smootherTest::PolyMeshReader::read(meshDirectory)),
        fineMatrix(harness::makeMatrix(mesh)),
        baseline(fineMatrix, controls())
    {
        levels.reserve(baseline.matrices().size());
        for (std::size_t levelIndex=0;
             levelIndex<baseline.matrices().size(); ++levelIndex)
        {
            const gamg::GAMGMatrix& ldu = baseline.matrices()[levelIndex];
            Level level;
            level.ldu = &ldu;
            level.naturalSource.resize(ldu.nCells());
            for (Foam::label cell=0; cell<ldu.nCells(); ++cell)
                level.naturalSource[cell] = 0.75 + std::sin(0.019*cell)
                    + 0.2*std::cos(0.071*cell);

            const fwgamg::NativeMatrixData native = nativeData(ldu);
            const auto addVariant = [&](Variant&& variant)
            {
                variant.source.resize(variant.matrix.nCells());
                for (Foam::label row=0; row<variant.matrix.nCells(); ++row)
                    variant.source[row] = level.naturalSource
                    [variant.matrix.newToOld()[row]];
                level.variants.push_back(std::move(variant));
            };

            Variant bounded;
            bounded.name = "W4_B";
            bounded.matrix = fwgamg::Matrix::buildAdaptiveGap
            (
                native, 512, 1024, 2048, &bounded.setup
            );
            bounded.permutationHash = w5HierarchyPermutationHash
            (
                bounded.matrix
            );
            addVariant(std::move(bounded));

            Variant expanded;
            expanded.name = "W4_EXT8K";
            expanded.matrix = fwgamg::Matrix::buildAdaptiveGap
            (
                native, 512, 1024, 8192, &expanded.setup
            );
            expanded.permutationHash = w5HierarchyPermutationHash
            (
                expanded.matrix
            );
            addVariant(std::move(expanded));

            Variant adaptive;
            adaptive.name = "W5";
            adaptive.matrix = fwgamg::Matrix::buildOneShotAdaptiveGap
            (
                native, &adaptive.oneShot, &adaptive.setup
            );
            adaptive.permutationHash = adaptive.oneShot.permutationHash;
            smootherTest::OneShotGapExpansionDiagnostics repeatedDiagnostics;
            const fwgamg::Matrix repeated =
                fwgamg::Matrix::buildOneShotAdaptiveGap
                (
                    native, &repeatedDiagnostics
                );
            adaptive.deterministic =
                repeated.newToOld() == adaptive.matrix.newToOld()
             && repeated.levelStarts() == adaptive.matrix.levelStarts()
             && repeatedDiagnostics.permutationHash
                == adaptive.oneShot.permutationHash;
            const Variant& w4b = level.variants.front();
            if (!adaptive.oneShot.decisionMade)
                adaptive.deterministic = adaptive.deterministic
                 && adaptive.matrix.newToOld() == w4b.matrix.newToOld()
                 && adaptive.matrix.levelStarts() == w4b.matrix.levelStarts()
                 && adaptive.permutationHash == w4b.permutationHash;
            else if (adaptive.oneShot.expanded)
                adaptive.deterministic = adaptive.deterministic
                 && adaptive.matrix.newToOld() != w4b.matrix.newToOld();
            else
                adaptive.deterministic = adaptive.deterministic
                 && adaptive.matrix.newToOld() == w4b.matrix.newToOld()
                 && adaptive.matrix.levelStarts() == w4b.matrix.levelStarts();
            addVariant(std::move(adaptive));
            levels.push_back(std::move(level));
        }
    }

    static std::uint64_t w5HierarchyPermutationHash
    (
        const fwgamg::Matrix& matrix
    )
    {
        std::uint64_t hash = 1469598103934665603ULL;
        for (const Foam::label cell : matrix.newToOld())
        {
            std::uint64_t value = static_cast<std::uint64_t>(cell);
            for (unsigned byte=0; byte<sizeof(value); ++byte)
            {
                hash ^= value & 0xffU;
                hash *= 1099511628211ULL;
                value >>= 8;
            }
        }
        return hash;
    }
};

struct Ih1w5FullSolveProblem
{
    smootherTest::PolyMeshTopology mesh;
    Foam::lduMatrix fineMatrix;
    Foam::scalarField source;
    Foam::scalarField initialPsi;
    gamg::GAMGTimingStats baselineTiming{true};
    fwgamg::TimingStats fwGsTiming{true};
    fwgamg::TimingStats fwW5Timing{true};
    std::unique_ptr<gamg::GAMGSolver> baseline;
    std::unique_ptr<fwgamg::Solver> fwGs;
    std::unique_ptr<fwgamg::Solver> fwW5;
    gamg::GAMGSolverPerformance baselineProfile;
    fwgamg::Performance fwGsProfile;
    fwgamg::Performance fwW5Profile;
    double baselineSetupMs = 0;
    double fwGsSetupMs = 0;
    double fwW5SetupMs = 0;

    explicit Ih1w5FullSolveProblem(const std::string& meshDirectory)
    :
        mesh(smootherTest::PolyMeshReader::read(meshDirectory)),
        fineMatrix(harness::makeMatrix(mesh)),
        source(fineMatrix.diag().size()),
        initialPsi(fineMatrix.diag().size(), 0.0)
    {
        for (Foam::label cell=0; cell<static_cast<Foam::label>(source.size()); ++cell)
            source[cell] = 0.75 + std::sin(0.019*cell)
                + 0.2*std::cos(0.071*cell);

        auto begin = std::chrono::steady_clock::now();
        baseline = std::make_unique<gamg::GAMGSolver>
        (
            fineMatrix, controls(), &baselineTiming,
            gamg::GAMGSpmvTraversal::NativeLdu
        );
        baselineSetupMs = std::chrono::duration<double, std::milli>
        (
            std::chrono::steady_clock::now() - begin
        ).count();

        fwgamg::Controls fwControls = hierarchyControls
        (
            fwgamg::RowOrdering::Natural,
            fwgamg::CoarseRenumbering::None
        );
        fwControls.spmvTraversal =
            fwgamg::SpmvTraversal::NativeFaceOrderDirectFlatEdgeWise;

        begin = std::chrono::steady_clock::now();
        fwGs = std::make_unique<fwgamg::Solver>
        (
            fineMatrix, fwControls, &fwGsTiming
        );
        fwGsSetupMs = std::chrono::duration<double, std::milli>
        (
            std::chrono::steady_clock::now() - begin
        ).count();

        fwControls.experimentalW5FirstThreeLevels = true;
        begin = std::chrono::steady_clock::now();
        fwW5 = std::make_unique<fwgamg::Solver>
        (
            fineMatrix, fwControls, &fwW5Timing
        );
        fwW5SetupMs = std::chrono::duration<double, std::milli>
        (
            std::chrono::steady_clock::now() - begin
        ).count();

        validateHierarchyAndSmoothers();
        Foam::scalarField psi = initialPsi;
        baselineProfile = baseline->solve(psi, source);
        psi = initialPsi;
        fwGsProfile = fwGs->solve(psi, source);
        psi = initialPsi;
        fwW5Profile = fwW5->solve(psi, source);
        validateSolveResults();

        // Profiling is a separate single-solve pass. The benchmark objects
        // retain their hierarchies, but their per-kernel clocks are disabled.
        baselineTiming.enabled(false);
        fwGsTiming.enabled = false;
        fwW5Timing.enabled = false;
    }

    void validateHierarchyAndSmoothers()
    {
        const auto& baseLevels = baseline->matrices();
        const auto& gsLevels = fwGs->hierarchy().matrices();
        const auto& w5Levels = fwW5->hierarchy().matrices();
        if (baseLevels.size() != gsLevels.size()
         || baseLevels.size() != w5Levels.size())
            throw std::runtime_error("full-solve GAMG hierarchy level mismatch");

        for (std::size_t level=0; level<baseLevels.size(); ++level)
        {
            const auto& base = baseLevels[level];
            const auto& gs = gsLevels[level];
            const auto& w5 = w5Levels[level];
            if (base.nCells() != gs.nCells() || base.nCells() != w5.nCells()
             || base.nFaces() != gs.nFaces() || base.nFaces() != w5.nFaces())
                throw std::runtime_error("full-solve hierarchy topology mismatch");
            if (gs.newToOld() != w5.newToOld()
             || gs.rowStarts() != w5.rowStarts()
             || gs.cols() != w5.cols()
             || gs.coeffs() != w5.coeffs()
             || gs.diag() != w5.diag()
             || gs.lduOrderDirectEdgeOwners()
                    != w5.lduOrderDirectEdgeOwners()
             || gs.lduOrderDirectEdgeColumns()
                    != w5.lduOrderDirectEdgeColumns()
             || gs.lduOrderDirectEdgeCoeffs()
                    != w5.lduOrderDirectEdgeCoeffs())
                throw std::runtime_error
                (
                    "W5 changed Native-face Direct-flat SpMV representation"
                );
            for (Foam::label cell=0; cell<base.nCells(); ++cell)
                if (gs.newToOld()[cell] != cell || w5.newToOld()[cell] != cell)
                    throw std::runtime_error
                    (
                        "full-solve SpMV hierarchy is not in natural index space"
                    );
            if (level < 3)
            {
                const auto& hierarchy = fwW5->hierarchy();
                const auto& decision = hierarchy.w5Decisions().at(level);
                if (!decision.enabled)
                    throw std::runtime_error("W5 was not built on L0-L2");
                const auto& order = hierarchy.w5SmootherOrder(level);
                if (order.size() != static_cast<std::size_t>(base.nCells()))
                    throw std::runtime_error("W5 smoother permutation size mismatch");
                std::vector<Foam::label> position(base.nCells(), -1);
                for (Foam::label row=0; row<base.nCells(); ++row)
                {
                    const Foam::label cell = order[row];
                    if (cell < 0 || cell >= base.nCells()
                     || position[cell] != -1)
                        throw std::runtime_error
                            ("W5 smoother ordering is not a permutation");
                    position[cell] = row;
                }
                for (Foam::label face=0; face<base.nFaces(); ++face)
                    if (position[base.lowerAddr()[face]]
                        >= position[base.upperAddr()[face]])
                        throw std::runtime_error("W5 ordering is not legal Kahn order");

                Foam::scalarField nativeSource(base.nCells());
                for (Foam::label cell=0; cell<base.nCells(); ++cell)
                    nativeSource[cell] = 0.75 + std::sin(0.019*cell)
                        + 0.2*std::cos(0.071*cell);
                Foam::scalarField reference(base.nCells(), 0.0);
                gamg::gaussSeidelSmooth(reference, base, nativeSource, 1);
                Foam::scalarField actual(base.nCells(), 0.0);
                hierarchy.smooth(level, actual, nativeSource, 1, false);
                if (actual != reference)
                    throw std::runtime_error("W5 smoother is not exact GS-equivalent");

                smootherTest::OneShotGapExpansionDiagnostics repeatDiagnostic;
                const fwgamg::Matrix repeat = fwgamg::Matrix::buildOneShotAdaptiveGap
                (
                    nativeData(base), &repeatDiagnostic
                );
                if (repeat.newToOld() != order
                 || repeat.levelStarts() != hierarchy.w5SmootherLevelStarts(level)
                 || repeatDiagnostic.permutationHash != decision.permutationHash)
                    throw std::runtime_error("W5 permutation is not deterministic");
            }
            else if (fwW5->hierarchy().w5Decisions()[level].enabled)
                throw std::runtime_error("W5 unexpectedly built above L2");
        }

    }

    void validateSolveResults() const
    {
        const double tolerance = 1e-8;
        const auto valid = [tolerance](const bool converged,
                                       const Foam::label iterations,
                                       const Foam::scalar residual)
        {
            return converged && iterations > 0 && std::isfinite(residual)
                && residual <= tolerance;
        };
        if (!valid(baselineProfile.converged, baselineProfile.iterations,
                   baselineProfile.finalResidual)
         || !valid(fwGsProfile.converged, fwGsProfile.iterations,
                   fwGsProfile.finalResidual)
         || !valid(fwW5Profile.converged, fwW5Profile.iterations,
                   fwW5Profile.finalResidual))
            throw std::runtime_error("full-solve convergence validation failed");
        std::cout << "W5_FULL_SOLVE_PREFLIGHT mesh=" << benchmarkMeshName
            << " levels=" << fwW5->hierarchy().size()
            << " baselineCycles=" << baselineProfile.iterations
            << " fwGSCycles=" << fwGsProfile.iterations
            << " fwW5Cycles=" << fwW5Profile.iterations
            << " baselineResidual=" << baselineProfile.finalResidual
            << " fwGSResidual=" << fwGsProfile.finalResidual
            << " fwW5Residual=" << fwW5Profile.finalResidual
            << " convergence=PASS hierarchy=PASS W5smoother=PASS\n";
    }
};

const char* w5DecisionName(const fwgamg::W5LevelDecision& decision)
{
    if (!decision.enabled) return "GS";
    if (!decision.decisionMade) return "INSUFFICIENT";
    return decision.expanded ? "EXPAND" : "KEEP";
}

void writeIh1w5FullSolveDiagnostics(const Ih1w5FullSolveProblem& problem)
{
    if (ih1w5FullSolveDiagnosticsDirectory.empty()) return;
    const std::filesystem::path directory(ih1w5FullSolveDiagnosticsDirectory);
    std::filesystem::create_directories(directory);
    const std::string prefix = safeFileName(benchmarkMeshName);
    std::ofstream summary(directory/(prefix + "_setup_solve.csv"));
    std::ofstream levels(directory/(prefix + "_level_smoother.csv"));
    if (!summary || !levels)
        throw std::runtime_error("cannot write W5 full-solve diagnostics");
    summary << "variant,setupWallMs,hierarchyOtherSetupMs,"
        "nativeFaceSpmvMetadataMs,w5OrderingAndPackingMs,"
        "profileSolveMs,smootherMs,spmvMs,solveMinusSpmvMs,"
        "setupPlusProfileSolveMs,vCycles,finalResidual,converged,"
        "extraSetupVsFwGSms\n";
    const double baselineBreakdownMs = 1000.0*
    (
        problem.baselineTiming.hierarchyBuildSeconds
      + problem.baselineTiming.coarseMatrixBuildSeconds
    );
    const auto writeSummary = [&](const char* variant, const double setupMs,
                                  const double otherSetupMs,
                                  const double spmvMs, const double w5Ms,
                                  const double profileSolveMs,
                                  const double smootherMs,
                                  const double profileSpmvMs,
                                  const Foam::label cycles,
                                  const Foam::scalar residual,
                                  const bool converged,
                                  const double extra)
    {
        summary << variant << ',' << setupMs << ',' << otherSetupMs << ','
            << spmvMs << ',' << w5Ms << ',' << profileSolveMs << ','
            << smootherMs << ',' << profileSpmvMs << ','
            << std::max(0.0, profileSolveMs - profileSpmvMs) << ','
            << setupMs + profileSolveMs << ',' << cycles << ',' << residual
            << ',' << (converged ? 1 : 0)
            << ',' << extra << '\n';
    };
    const auto sumSetup = [](const auto& setupValues, const auto& selector)
    {
        double result = 0;
        for (std::size_t level=0; level<setupValues.size(); ++level)
            result += selector(setupValues[level], level);
        return result;
    };
    const double fwGsSpmvMs = sumSetup
    (
        problem.fwGsTiming.levelSetup,
        [](const fwgamg::LevelSetupTiming& value, std::size_t)
        { return 1000.0*value.directFlatEdgeMetadataSeconds; }
    );
    const double fwW5SpmvMs = sumSetup
    (
        problem.fwW5Timing.levelSetup,
        [](const fwgamg::LevelSetupTiming& value, std::size_t)
        { return 1000.0*value.directFlatEdgeMetadataSeconds; }
    );
    double w5OrderingMs = 0;
    for (std::size_t level=0; level<3; ++level)
        w5OrderingMs += 1000.0*
            problem.fwW5->hierarchy().w5SetupWallSeconds()[level];
    const auto sumGAMGLevelSeconds = [](const auto& levelTimings,
                                       const auto& selector)
    {
        double result = 0;
        for (const auto& level : levelTimings) result += selector(level);
        return result;
    };
    const double baselineSmootherMs = 1000.0*sumGAMGLevelSeconds
    (
        problem.baselineTiming.levels,
        [](const gamg::GAMGLevelTiming& level)
        { return level.smoothing.seconds; }
    );
    const double baselineAmulMs = 1000.0*sumGAMGLevelSeconds
    (
        problem.baselineTiming.levels,
        [](const gamg::GAMGLevelTiming& level)
        { return level.amul.seconds; }
    );
    // This is the instrumented single-solve profile. The report uses the
    // uninstrumented median from Google Benchmark for setup-plus-solve.
    writeSummary
    (
        "BaselineGAMG_GS", problem.baselineSetupMs, baselineBreakdownMs, 0, 0,
        problem.baselineTiming.solveDurations.empty() ? 0.0
            : 1000.0*problem.baselineTiming.solveDurations.back(),
        baselineSmootherMs, baselineAmulMs,
        problem.baselineProfile.iterations,
        problem.baselineProfile.finalResidual,
        problem.baselineProfile.converged, 0
    );
    const auto fwSmootherMs = [](const fwgamg::TimingStats& stats)
    {
        double result = 0;
        for (const auto& level : stats.levels)
            result += level.preSmooth.seconds + level.postSmooth.seconds
                + level.fusedSmoothSpmv.seconds;
        return 1000.0*result;
    };
    const auto fwSpmvMs = [](const fwgamg::TimingStats& stats)
    {
        double result = 0;
        for (const auto& level : stats.levels) result += level.spmv.seconds;
        return 1000.0*result;
    };
    writeSummary
    (
        "fwGAMG_GS", problem.fwGsSetupMs,
        std::max(0.0, problem.fwGsSetupMs - fwGsSpmvMs), fwGsSpmvMs, 0,
        problem.fwGsTiming.solveDurations.empty() ? 0.0
            : 1000.0*problem.fwGsTiming.solveDurations.back(),
        fwSmootherMs(problem.fwGsTiming), fwSpmvMs(problem.fwGsTiming),
        problem.fwGsProfile.iterations, problem.fwGsProfile.finalResidual,
        problem.fwGsProfile.converged, 0
    );
    writeSummary
    (
        "fwGAMG_W5_L0_L2", problem.fwW5SetupMs,
        std::max(0.0, problem.fwW5SetupMs - fwW5SpmvMs - w5OrderingMs),
        fwW5SpmvMs,
        w5OrderingMs,
        problem.fwW5Timing.solveDurations.empty() ? 0.0
            : 1000.0*problem.fwW5Timing.solveDurations.back(),
        fwSmootherMs(problem.fwW5Timing), fwSpmvMs(problem.fwW5Timing),
        problem.fwW5Profile.iterations,
        problem.fwW5Profile.finalResidual, problem.fwW5Profile.converged,
        problem.fwW5SetupMs - problem.fwGsSetupMs
    );

    levels << "level,cells,faces,variant,smoother,decision,eligibleSamples,"
        "upperEvents,chunks,firstEligibleChunk,decisionChunk,"
        "processedCellsAtDecision,finalMaxWidth,permutationHash,"
        "w5OrderingSetupMs,smootherCalls,smootherSweeps,"
        "smootherTotalMs,meanCallMs\n";
    const auto& decisions = problem.fwW5->hierarchy().w5Decisions();
    for (std::size_t level=0; level<problem.fwW5->hierarchy().size(); ++level)
    {
        const auto& matrix = problem.fwW5->hierarchy()[level];
        const auto& a = problem.baselineTiming.levels[level];
        const auto& b = problem.fwGsTiming.levels[level];
        const auto& c = problem.fwW5Timing.levels[level];
        const auto& decision = decisions[level];
        const auto emit = [&](const char* variant, const char* smoother,
                              const char* state, Foam::label eligible,
                              Foam::label upper, Foam::label chunks,
                              Foam::label firstEligible,
                              Foam::label decisionChunk,
                              Foam::label processedCells,
                              Foam::label finalMaxWidth,
                              std::uint64_t permutationHash,
                              double setupMs, std::size_t calls,
                              std::size_t sweeps, double seconds)
        {
            levels << level << ',' << matrix.nCells() << ',' << matrix.nFaces()
                << ',' << variant << ',' << smoother << ',' << state << ','
                << eligible << ',' << upper << ',' << chunks << ','
                << firstEligible << ',' << decisionChunk << ','
                << processedCells << ',' << finalMaxWidth << ','
                << permutationHash << ',' << setupMs << ',' << calls << ','
                << sweeps << ',' << 1000.0*seconds
                << ',' << (calls ? 1000.0*seconds/calls : 0.0) << '\n';
        };
        const std::size_t fwGsCalls = b.preSmooth.calls + b.postSmooth.calls;
        const std::size_t fwGsSweeps = b.preSweeps + b.postSweeps;
        const double fwGsSeconds = b.preSmooth.seconds + b.postSmooth.seconds;
        const std::size_t fwW5Calls = c.preSmooth.calls + c.postSmooth.calls;
        const std::size_t fwW5Sweeps = c.preSweeps + c.postSweeps;
        const double fwW5Seconds = c.preSmooth.seconds + c.postSmooth.seconds;
        emit("BaselineGAMG_GS", "GS", "GS", 0, 0, 0,
             -1, -1, 0, 0, 0, 0,
             a.smoothing.calls, a.smoothingSweeps, a.smoothing.seconds);
        emit("fwGAMG_GS", "GS", "GS", 0, 0, 0,
             -1, -1, 0, 0, 0, 0,
             fwGsCalls, fwGsSweeps, fwGsSeconds);
        emit("fwGAMG_W5_L0_L2", level < 3 ? "W5" : "GS",
             w5DecisionName(decision), decision.eligibleSamples,
             decision.upperEdgeCount, decision.chunks,
             decision.firstEligibleChunk, decision.decisionChunk,
             decision.processedCellsAtDecision, decision.finalMaxWidth,
             decision.permutationHash,
             decision.enabled ? 1000.0*
                 problem.fwW5->hierarchy().w5SetupWallSeconds()[level] : 0,
             fwW5Calls, fwW5Sweeps, fwW5Seconds);
    }
    if (!summary || !levels)
        throw std::runtime_error("failed writing W5 full-solve diagnostics");
}

void prepareIh1w5FullSolveHugePages(const Ih1w5FullSolveProblem& problem)
{
    if (!explicitHugePages) return;
    for (std::size_t level=0; level<problem.baseline->matrices().size(); ++level)
    {
        const auto& matrix = problem.baseline->matrices()[level];
        const std::string prefix = "FullSolve.L" + std::to_string(level) + '.';
        adviseAndCollapseHugePages(prefix + "LDU.lower", matrix.lowerAddr());
        adviseAndCollapseHugePages(prefix + "LDU.upperAddr", matrix.upperAddr());
        adviseAndCollapseHugePages(prefix + "LDU.upper", matrix.upper());
        adviseAndCollapseHugePages(prefix + "LDU.diag", matrix.diag());
        const auto& gs = problem.fwGs->hierarchy()[level];
        adviseAndCollapseHugePages(prefix + "rowStarts", gs.rowStarts());
        adviseAndCollapseHugePages(prefix + "levelStarts", gs.levelStarts());
        adviseAndCollapseHugePages(prefix + "cols", gs.cols());
        adviseAndCollapseHugePages(prefix + "coeffs", gs.coeffs());
        adviseAndCollapseHugePages(prefix + "diagFw", gs.diag());
        adviseAndCollapseHugePages(prefix + "faceOwners",
            gs.lduOrderDirectEdgeOwners());
        adviseAndCollapseHugePages(prefix + "faceColumns",
            gs.lduOrderDirectEdgeColumns());
        adviseAndCollapseHugePages(prefix + "faceCoeffs",
            gs.lduOrderDirectEdgeCoeffs());
        if (level < 3)
        {
            const auto& smoother =
                problem.fwW5->hierarchy().w5SmootherMatrix(level);
            adviseAndCollapseHugePages(prefix + "w5.rowStarts",
                smoother.rowStarts());
            adviseAndCollapseHugePages(prefix + "w5.levelStarts",
                smoother.levelStarts());
            adviseAndCollapseHugePages(prefix + "w5.newToOld",
                smoother.newToOld());
            adviseAndCollapseHugePages(prefix + "w5.oldToNew",
                smoother.oldToNew());
            adviseAndCollapseHugePages(prefix + "w5.cols", smoother.cols());
            adviseAndCollapseHugePages(prefix + "w5.coeffs",
                smoother.coeffs());
            adviseAndCollapseHugePages(prefix + "w5.diag", smoother.diag());
        }
    }
    adviseAndCollapseHugePages("FullSolve.source", problem.source);
    adviseAndCollapseHugePages("FullSolve.initialPsi", problem.initialPsi);
    std::cout << std::flush;
}

void registerIh1w5FullSolveBenchmarks(const Ih1w5FullSolveProblem& problem)
{
    const auto registerOne = [&](const std::string& name,
                                 const double setupMs,
                                 auto* solver)
    {
        benchmark::RegisterBenchmark
        (
            name.c_str(),
            [&problem, setupMs, solver](benchmark::State& state)
            {
                Foam::scalarField psi(problem.initialPsi.size(), 0.0);
                if (explicitHugePages)
                    adviseAndCollapseHugePages("FullSolve.iterationPsi", psi, false);
                for (auto unused : state)
                {
                    static_cast<void>(unused);
                    state.PauseTiming();
                    std::copy(problem.initialPsi.begin(),
                              problem.initialPsi.end(), psi.begin());
                    state.ResumeTiming();
                    const auto performance = solver->solve(psi, problem.source);
                    benchmark::DoNotOptimize(&performance.finalResidual);
                    benchmark::ClobberMemory();
                    state.counters["vCycles"] = performance.iterations;
                    state.counters["finalResidual"] = performance.finalResidual;
                    state.counters["converged"] = performance.converged ? 1.0 : 0.0;
                    state.counters["setupMs"] = setupMs;
                }
            }
        )->UseRealTime()->MinTime(0.05);
    };
    registerOne
    (
        "FullSolve/" + benchmarkMeshName + "/A_BaselineGAMG_GS",
        problem.baselineSetupMs, problem.baseline.get()
    );
    registerOne
    (
        "FullSolve/" + benchmarkMeshName + "/B_fwGAMG_GS",
        problem.fwGsSetupMs, problem.fwGs.get()
    );
    registerOne
    (
        "FullSolve/" + benchmarkMeshName + "/C_fwGAMG_W5_L0_L2",
        problem.fwW5SetupMs, problem.fwW5.get()
    );
}

struct ReleaseImpactFocusedProblem
{
    struct Variant
    {
        Foam::label width = 0;
        fwgamg::Matrix matrix;
        Foam::scalarField source;
        fwgamg::LevelSetupTiming setup;
        std::vector<smootherTest::ReleaseImpactChunkDiagnostic> diagnostics;
        bool deterministic = false;
    };

    smootherTest::PolyMeshTopology mesh;
    Foam::lduMatrix fineMatrix;
    gamg::GAMGMatrix ldu;
    Foam::scalarField naturalSource;
    std::vector<std::size_t> naturalWidths;
    std::vector<Variant> variants;

    explicit ReleaseImpactFocusedProblem(const std::string& meshDirectory)
    :
        mesh(smootherTest::PolyMeshReader::read(meshDirectory)),
        fineMatrix(harness::makeMatrix(mesh)),
        ldu(gamg::GAMGMatrix::fromLduMatrix(fineMatrix)),
        naturalSource(ldu.nCells()),
        naturalWidths(naturalDependencyWidths(ldu))
    {
        for (Foam::label cell=0; cell<ldu.nCells(); ++cell)
            naturalSource[cell] = 0.75 + std::sin(0.019*cell)
                + 0.2*std::cos(0.071*cell);

        Foam::labelField ownerStarts(ldu.nCells() + 1, 0);
        for (const Foam::label owner : ldu.lowerAddr())
            ++ownerStarts[owner + 1];
        for (Foam::label cell=0; cell<ldu.nCells(); ++cell)
            ownerStarts[cell + 1] += ownerStarts[cell];

        const fwgamg::NativeMatrixData native = nativeData(ldu);
        for (const Foam::label width : {256, 512, 1024, 2048, 4096, 8192})
        {
            Variant variant;
            variant.width = width;
            variant.matrix = fwgamg::Matrix::buildReleaseDiagnostic
            (
                native, width, &variant.diagnostics, &variant.setup
            );
            variant.source.resize(variant.matrix.nCells());
            for (Foam::label row=0; row<variant.matrix.nCells(); ++row)
                variant.source[row] =
                    naturalSource[variant.matrix.newToOld()[row]];
            const smootherTest::IndexKahnOrdering ordinary =
                smootherTest::makeIndexKahnOrdering
                (
                    ldu.nCells(), ownerStarts, ldu.upperAddr(), width
                );
            const smootherTest::IndexKahnOrdering repeated =
                smootherTest::makeIndexKahnOrderingReleaseDiagnostic
                (
                    ldu.nCells(), ownerStarts, ldu.upperAddr(), width, nullptr
                );
            variant.deterministic =
                repeated.newToOld == variant.matrix.newToOld()
             && repeated.levelStarts == variant.matrix.levelStarts()
             && ordinary.newToOld == variant.matrix.newToOld()
             && ordinary.levelStarts == variant.matrix.levelStarts();
            variants.push_back(std::move(variant));
        }
    }
};

std::string consumeMesh(int& argc, char** argv)
{
#ifdef SMOOTHER_TEST_DEFAULT_MESH
    std::string mesh = SMOOTHER_TEST_DEFAULT_MESH;
#else
    std::string mesh;
#endif
    int destination = 1;
    for (int source=1; source<argc; ++source)
    {
        const std::string argument = argv[source];
        if (argument.rfind("--mesh=", 0) == 0) mesh = argument.substr(7);
        else if (argument == "--gamg_explicit_thp") explicitHugePages = true;
        else if (argument == "--gamg_benchmark_ldu_thp")
            benchmarkLduHugePages = true;
        else if (argument == "--gamg_production_ih1_only")
            productionIh1Only = true;
        else if (argument == "--gamg_ih1w2_width_sweep")
            ih1w2WidthSweep = true;
        else if (argument == "--gamg_ih1w3") ih1w3Experiment = true;
        else if (argument == "--gamg_ih1w4") ih1w4Experiment = true;
        else if (argument == "--gamg_ih1w5") ih1w5Experiment = true;
        else if (argument == "--gamg_ih1w5_oneshot")
            ih1w5OneShotExperiment = true;
        else if (argument == "--gamg_ih1w5_hierarchy")
            ih1w5HierarchyExperiment = true;
        else if (argument == "--gamg_ih1w5_full_solve")
            ih1w5FullSolveExperiment = true;
        else if
        (
            argument.rfind("--gamg_ih1w5_full_solve_diagnostics=", 0) == 0
        )
        {
            ih1w5FullSolveExperiment = true;
            ih1w5FullSolveDiagnosticsDirectory = argument.substr
            (
                sizeof("--gamg_ih1w5_full_solve_diagnostics=") - 1
            );
        }
        else if
        (
            argument.rfind("--gamg_ih1w5_hierarchy_trace_dir=", 0) == 0
        )
        {
            ih1w5HierarchyExperiment = true;
            ih1w5HierarchyTraceDirectory = argument.substr
            (
                sizeof("--gamg_ih1w5_hierarchy_trace_dir=") - 1
            );
        }
        else if
        (
            argument.rfind("--gamg_ih1w5_oneshot_trace_dir=", 0) == 0
        )
        {
            ih1w5OneShotExperiment = true;
            ih1w5OneShotTraceDirectory = argument.substr
            (
                sizeof("--gamg_ih1w5_oneshot_trace_dir=") - 1
            );
        }
        else if (argument == "--gamg_ih1w4_extended_range")
            ih1w4ExtendedRange = true;
        else if (argument == "--gamg_w4_sequence_experiment")
            w4SequenceExperiment = true;
        else if (argument.rfind("--gamg_w4_sequence_trace_dir=", 0) == 0)
        {
            w4SequenceExperiment = true;
            w4SequenceTraceDirectory = argument.substr
            (
                sizeof("--gamg_w4_sequence_trace_dir=") - 1
            );
        }
        else if (argument.rfind("--gamg_ih1w4_width_comparison=", 0) == 0)
        {
            ih1w4WidthComparison = true;
            ih1w4WidthComparisonProfile = argument.substr
            (
                sizeof("--gamg_ih1w4_width_comparison=") - 1
            );
            if (ih1w4WidthComparisonProfile != "IH1W4_A"
             && ih1w4WidthComparisonProfile != "IH1W4_B"
             && ih1w4WidthComparisonProfile != "IH1W4_C")
                throw std::runtime_error
                (
                    "width comparison profile must be IH1W4_A/B/C"
                );
        }
        else if (argument == "--gamg_release_impact")
            releaseImpactExperiment = true;
        else if (argument == "--gamg_coeff_phase_sweep")
            coefficientPhaseSweep = true;
        else if (argument == "--gamg_w5_indexing_experiment")
            w5IndexingExperiment = true;
        else if (argument == "--gamg_w5_natural_psi")
            w5NaturalPsiExperiment = true;
        else if (argument == "--gamg_ih1_natural_progression")
            ih1NaturalProgressionExperiment = true;
        else if (argument == "--gamg_ih1_natural_progression_no_packed")
        {
            ih1NaturalProgressionExperiment = true;
            ih1NaturalProgressionSkipPacked = true;
        }
        else if (argument == "--gamg_gs_ih1_workspace_revalidation")
        {
            gsIh1WorkspaceRevalidation = true;
            ih1NaturalProgressionExperiment = true;
            ih1NaturalProgressionSkipPacked = true;
        }
        else if (argument == "--gamg_w5_packed_vs_gs")
        {
            // Reuse the validated natural-progression fixture and workspace
            // timing path, but retain its W5 packed Matrix for the third arm.
            w5PackedVsGsBenchmark = true;
            gsIh1WorkspaceRevalidation = true;
            ih1NaturalProgressionExperiment = true;
        }
        else if (argument == "--gamg_ih1bpr_revalidation")
        {
            ih1BprFocusedBenchmark = true;
            gsIh1WorkspaceRevalidation = true;
            ih1NaturalProgressionExperiment = true;
            ih1NaturalProgressionSkipPacked = true;
        }
        else if (argument == "--gamg_ih1rp_sweep_revalidation")
        {
            ih1RpFocusedBenchmark = true;
            gsIh1WorkspaceRevalidation = true;
            ih1NaturalProgressionExperiment = true;
            ih1NaturalProgressionSkipPacked = true;
        }
        else if (argument == "--gamg_ih1rp_preflight_only")
        {
            ih1RpFocusedBenchmark = true;
            ih1RpPreflightOnly = true;
            gsIh1WorkspaceRevalidation = true;
            ih1NaturalProgressionExperiment = true;
            ih1NaturalProgressionSkipPacked = true;
            gsIh1WorkspaceRepetitions = 0;
        }
        else if (argument.rfind("--gamg_gs_ih1_workspace_repetitions=", 0) == 0)
            gsIh1WorkspaceRepetitions = std::stoi(argument.substr
            (
                sizeof("--gamg_gs_ih1_workspace_repetitions=") - 1
            ));
        else if (argument.rfind("--gamg_gs_ih1_workspace_sweeps_per_call=", 0) == 0)
            gsIh1WorkspaceSweepsPerCall = std::stoi(argument.substr
            (
                sizeof("--gamg_gs_ih1_workspace_sweeps_per_call=") - 1
            ));
        else if (argument.rfind("--gamg_gs_ih1_workspace_total_sweeps=", 0) == 0)
            gsIh1WorkspaceTotalSweeps = std::stoi(argument.substr
            (
                sizeof("--gamg_gs_ih1_workspace_total_sweeps=") - 1
            ));
        else if (argument.rfind("--gamg_gs_ih1_workspace_output=", 0) == 0)
            gsIh1WorkspaceOutputPath = argument.substr
            (
                sizeof("--gamg_gs_ih1_workspace_output=") - 1
            );
        else if (argument == "--gamg_fixture_reconciliation")
            fixtureReconciliationExperiment = true;
        else if (argument.rfind("--gamg_memory_context_mode=", 0) == 0)
            memoryContextMode = argument.substr
            (
                sizeof("--gamg_memory_context_mode=") - 1
            );
        else if (argument.rfind("--gamg_memory_context_repetitions=", 0) == 0)
            memoryContextRepetitions = std::stoi(argument.substr
            (
                sizeof("--gamg_memory_context_repetitions=") - 1
            ));
        else if (argument.rfind("--gamg_memory_context_extra_psi=", 0) == 0)
            memoryContextExtraPsiBuffers = std::stoi(argument.substr
            (
                sizeof("--gamg_memory_context_extra_psi=") - 1
            ));
        else if (argument == "--gamg_memory_context_no_extra_psi_thp")
            memoryContextAdviseExtraPsi = false;
        else if (argument.rfind("--gamg_fixture_reconciliation_report=", 0) == 0)
            fixtureReconciliationReportPath = argument.substr
            (
                sizeof("--gamg_fixture_reconciliation_report=") - 1
            );
        else if (argument.rfind("--gamg_ih1_natural_progression_report=", 0) == 0)
            ih1NaturalProgressionReportPath = argument.substr
            (
                sizeof("--gamg_ih1_natural_progression_report=") - 1
            );
        else if (argument.rfind("--gamg_ih1_natural_progression_permutation_dir=", 0) == 0)
            ih1NaturalProgressionPermutationDirectory = argument.substr
            (
                sizeof("--gamg_ih1_natural_progression_permutation_dir=") - 1
            );
        else if (argument.rfind("--gamg_w5_indexing_report=", 0) == 0)
            w5IndexingReportPath = argument.substr
            (
                sizeof("--gamg_w5_indexing_report=") - 1
            );
        else if (argument.rfind("--gamg_ih1w5_w4=", 0) == 0)
        {
            ih1w5Experiment = true;
            ih1w5W4Profile = argument.substr
            (
                sizeof("--gamg_ih1w5_w4=") - 1
            );
        }
        else if (argument.rfind("--gamg_ih1w5_trace_dir=", 0) == 0)
        {
            ih1w5Experiment = true;
            ih1w5TraceDirectory = argument.substr
            (
                sizeof("--gamg_ih1w5_trace_dir=") - 1
            );
        }
        else if (argument.rfind("--gamg_release_impact_trace_dir=", 0) == 0)
        {
            releaseImpactExperiment = true;
            releaseImpactTraceDirectory = argument.substr
            (
                sizeof("--gamg_release_impact_trace_dir=") - 1
            );
        }
        else if (argument.rfind("--gamg_ih1w4_batch=", 0) == 0)
        {
            ih1w4Experiment = true;
            ih1w4Batch = argument.substr(19);
            if (ih1w4Batch != "all" && ih1w4Batch != "fixed"
             && ih1w4Batch != "adaptive")
                throw std::runtime_error
                (
                    "--gamg_ih1w4_batch must be all, fixed or adaptive"
                );
        }
        else if (argument.rfind("--gamg_dump_permutations=", 0) == 0)
            permutationDumpDirectory = argument.substr(25);
        else if (argument == "--gamg_dump_permutations_only")
            permutationDumpOnly = true;
        else if (argument.rfind("--gamg_mesh_name=", 0) == 0)
            benchmarkMeshName = argument.substr(17);
        else if (argument.rfind("--gamg_vtune_smoother=", 0) == 0)
            vtuneSmoother = argument.substr(22);
        else if (argument.rfind("--gamg_smoother_profile_call_mode=", 0) == 0)
            smootherProfileCallMode = argument.substr(34);
        else if (argument.rfind("--gamg_vtune_sweeps=", 0) == 0)
            vtuneSweeps = std::stoi(argument.substr(20));
        else if (argument.rfind("--gamg_vtune_warmup_sweeps=", 0) == 0)
            vtuneWarmupSweeps = std::stoi(argument.substr(27));
        else if (argument == "--gamg_amd_profile_roi") amdProfileRoi = true;
        else if (argument == "--gamg_amd_pcm_signal_roi")
            amdPcmSignalRoi = true;
        else argv[destination++] = argv[source];
    }
    argc = destination;
    if (mesh.empty()) throw std::runtime_error("--mesh=POLYMESH_DIR is required");
    return mesh;
}

void prepareHugePages(const Problem& problem)
{
    if (!explicitHugePages) return;

    for (std::size_t level=0; level<problem.natural.size(); ++level)
    {
        // The focused IH1W4 experiment registers only L0.  Avoid consuming
        // explicit collapse capacity for coarse-level arrays that never enter
        // the timed benchmark.
        if ((ih1w4Experiment || ih1w5Experiment
             || ih1w5OneShotExperiment) && level != 0) continue;
        const gamg::GAMGMatrix& ldu = problem.baseline.matrices()[level];
        const fwgamg::Matrix& natural = problem.natural[level];
        const std::string prefix = "L" + std::to_string(level) + '.';

        adviseAndCollapseHugePages
        (
            prefix + "LDU.lowerAddr", ldu.lowerAddr()
        );
        adviseAndCollapseHugePages
        (
            prefix + "LDU.upperAddr", ldu.upperAddr()
        );
        adviseAndCollapseHugePages(prefix + "LDU.upper", ldu.upper());
        adviseAndCollapseHugePages(prefix + "LDU.diag", ldu.diag());
        adviseAndCollapseHugePages
        (
            prefix + "LDU.field", problem.naturalSource[level]
        );

        if (!(ih1w4Experiment || ih1w5Experiment
              || ih1w5OneShotExperiment))
        {
            adviseAndCollapseHugePages
            (
                prefix + "fw.directEdgeOwners", natural.directEdgeOwners()
            );
            adviseAndCollapseHugePages
            (
                prefix + "fw.directEdgeColumns", natural.directEdgeColumns()
            );
            adviseAndCollapseHugePages
            (
                prefix + "fw.directEdgeCoeffs", natural.directEdgeCoeffs()
            );
            adviseAndCollapseHugePages
            (
                prefix + "fw.lduEdgeOwners",
                natural.lduOrderDirectEdgeOwners()
            );
            adviseAndCollapseHugePages
            (
                prefix + "fw.lduEdgeColumns",
                natural.lduOrderDirectEdgeColumns()
            );
            adviseAndCollapseHugePages
            (
                prefix + "fw.lduEdgeCoeffs",
                natural.lduOrderDirectEdgeCoeffs()
            );
            adviseAndCollapseHugePages(prefix + "fw.diag", natural.diag());
        }

        for (const Problem::WidthSweep& variant : problem.widthSweeps)
        {
            const fwgamg::Matrix& matrix = variant.matrices[level];
            const std::string widthPrefix = prefix + "IH1W"
                + std::to_string(variant.width) + '.';
            adviseAndCollapseHugePages
            (
                widthPrefix + "levelStarts", matrix.levelStarts()
            );
            adviseAndCollapseHugePages
            (
                widthPrefix + "rowStarts", matrix.rowStarts()
            );
            adviseAndCollapseHugePages(widthPrefix + "cols", matrix.cols());
            adviseAndCollapseHugePages
            (
                widthPrefix + "coeffs", matrix.coeffs()
            );
            adviseAndCollapseHugePages(widthPrefix + "diag", matrix.diag());
            adviseAndCollapseHugePages
            (
                widthPrefix + "source", variant.sources[level]
            );
        }

        for (const Problem::WidthSweep& variant : problem.orientedWidthSweeps)
        {
            const fwgamg::Matrix& oriented = variant.matrices[level];
            const std::string orientedPrefix = prefix + "IH1W2_"
                + std::to_string(variant.width) + '.';
            adviseAndCollapseHugePages
            (
                orientedPrefix + "levelStarts", oriented.levelStarts()
            );
            adviseAndCollapseHugePages
            (
                orientedPrefix + "rowStarts", oriented.rowStarts()
            );
            adviseAndCollapseHugePages
            (
                orientedPrefix + "cols", oriented.cols()
            );
            adviseAndCollapseHugePages
            (
                orientedPrefix + "coeffs", oriented.coeffs()
            );
            adviseAndCollapseHugePages
            (
                orientedPrefix + "diag", oriented.diag()
            );
            adviseAndCollapseHugePages
            (
                orientedPrefix + "source", variant.sources[level]
            );
        }

        for (const Problem::WidthSweep& variant : problem.slidingWindowSweeps)
        {
            const fwgamg::Matrix& sliding = variant.matrices[level];
            const std::string slidingPrefix = prefix + "IH1W3_W1024_S"
                + std::to_string(variant.width) + '.';
            adviseAndCollapseHugePages
            (
                slidingPrefix + "levelStarts", sliding.levelStarts()
            );
            adviseAndCollapseHugePages
            (
                slidingPrefix + "rowStarts", sliding.rowStarts()
            );
            adviseAndCollapseHugePages
            (
                slidingPrefix + "cols", sliding.cols()
            );
            adviseAndCollapseHugePages
            (
                slidingPrefix + "coeffs", sliding.coeffs()
            );
            adviseAndCollapseHugePages
            (
                slidingPrefix + "diag", sliding.diag()
            );
            adviseAndCollapseHugePages
            (
                slidingPrefix + "source", variant.sources[level]
            );
        }

        for
        (
            const Problem::AdaptiveGapSweep& variant
          : problem.adaptiveGapSweeps
        )
        {
            const fwgamg::Matrix& adaptive = variant.matrices[level];
            const std::string adaptivePrefix = prefix + variant.name + '.';
            adviseAndCollapseHugePages
            (
                adaptivePrefix + "levelStarts", adaptive.levelStarts()
            );
            adviseAndCollapseHugePages
            (
                adaptivePrefix + "rowStarts", adaptive.rowStarts()
            );
            adviseAndCollapseHugePages
            (
                adaptivePrefix + "cols", adaptive.cols()
            );
            adviseAndCollapseHugePages
            (
                adaptivePrefix + "coeffs", adaptive.coeffs()
            );
            adviseAndCollapseHugePages
            (
                adaptivePrefix + "diag", adaptive.diag()
            );
            adviseAndCollapseHugePages
            (
                adaptivePrefix + "source", variant.sources[level]
            );
        }

        for (const Problem::ReadyFractionSweep& variant : problem.readyFractionSweeps)
        {
            const fwgamg::Matrix& adaptive = variant.matrix;
            const std::string adaptivePrefix = prefix + variant.name + '.';
            adviseAndCollapseHugePages
            (
                adaptivePrefix + "levelStarts", adaptive.levelStarts()
            );
            adviseAndCollapseHugePages
            (
                adaptivePrefix + "rowStarts", adaptive.rowStarts()
            );
            adviseAndCollapseHugePages
            (
                adaptivePrefix + "cols", adaptive.cols()
            );
            adviseAndCollapseHugePages
            (
                adaptivePrefix + "coeffs", adaptive.coeffs()
            );
            adviseAndCollapseHugePages
            (
                adaptivePrefix + "diag", adaptive.diag()
            );
            adviseAndCollapseHugePages
            (
                adaptivePrefix + "source", variant.source
            );
        }

        // The focused IH1W4 benchmark never executes the older U/S/C/W2
        // schedules.  Leaving those allocations on ordinary pages avoids
        // exhausting explicit huge-page collapse capacity on large meshes.
        if (ih1w4Experiment || ih1w5Experiment) continue;

        const fwgamg::Matrix& unbounded = problem.unboundedMatrices[level];
        const std::string unboundedPrefix = prefix + "IH1U.";
        adviseAndCollapseHugePages
        (
            unboundedPrefix + "levelStarts", unbounded.levelStarts()
        );
        adviseAndCollapseHugePages
        (
            unboundedPrefix + "rowStarts", unbounded.rowStarts()
        );
        adviseAndCollapseHugePages
        (
            unboundedPrefix + "cols", unbounded.cols()
        );
        adviseAndCollapseHugePages
        (
            unboundedPrefix + "coeffs", unbounded.coeffs()
        );
        adviseAndCollapseHugePages
        (
            unboundedPrefix + "diag", unbounded.diag()
        );
        adviseAndCollapseHugePages
        (
            unboundedPrefix + "source", problem.unboundedSources[level]
        );

        const fwgamg::Matrix& sliced = problem.slicedMatrices[level];
        const std::string slicedPrefix = prefix + "IH1S1024.";
        adviseAndCollapseHugePages
        (
            slicedPrefix + "levelStarts", sliced.levelStarts()
        );
        adviseAndCollapseHugePages
        (
            slicedPrefix + "rowStarts", sliced.rowStarts()
        );
        adviseAndCollapseHugePages(slicedPrefix + "cols", sliced.cols());
        adviseAndCollapseHugePages(slicedPrefix + "coeffs", sliced.coeffs());
        adviseAndCollapseHugePages(slicedPrefix + "diag", sliced.diag());
        adviseAndCollapseHugePages
        (
            slicedPrefix + "source", problem.slicedSources[level]
        );

        const fwgamg::Matrix& continuing = problem.continuingMatrices[level];
        const std::string continuingPrefix = prefix + "IH1C1024.";
        adviseAndCollapseHugePages
        (
            continuingPrefix + "levelStarts", continuing.levelStarts()
        );
        adviseAndCollapseHugePages
        (
            continuingPrefix + "rowStarts", continuing.rowStarts()
        );
        adviseAndCollapseHugePages
        (
            continuingPrefix + "cols", continuing.cols()
        );
        adviseAndCollapseHugePages
        (
            continuingPrefix + "coeffs", continuing.coeffs()
        );
        adviseAndCollapseHugePages
        (
            continuingPrefix + "diag", continuing.diag()
        );
        adviseAndCollapseHugePages
        (
            continuingPrefix + "source", problem.continuingSources[level]
        );

        const fwgamg::Matrix& frontierContinuing =
            problem.frontierContinuingMatrices[level];
        const std::string frontierContinuingPrefix =
            prefix + "IH1C2_1024.";
        adviseAndCollapseHugePages
        (
            frontierContinuingPrefix + "levelStarts",
            frontierContinuing.levelStarts()
        );
        adviseAndCollapseHugePages
        (
            frontierContinuingPrefix + "rowStarts",
            frontierContinuing.rowStarts()
        );
        adviseAndCollapseHugePages
        (
            frontierContinuingPrefix + "cols", frontierContinuing.cols()
        );
        adviseAndCollapseHugePages
        (
            frontierContinuingPrefix + "coeffs", frontierContinuing.coeffs()
        );
        adviseAndCollapseHugePages
        (
            frontierContinuingPrefix + "diag", frontierContinuing.diag()
        );
        adviseAndCollapseHugePages
        (
            frontierContinuingPrefix + "source",
            problem.frontierContinuingSources[level]
        );
    }
    std::cout << std::flush;
}

void addCounters
(
    benchmark::State& state,
    const Foam::label cells,
    const Foam::label faces
)
{
    const double nnz = static_cast<double>(cells) + 2.0*faces;
    state.counters["cells"] = cells;
    state.counters["nnz"] = nnz;
    state.counters["avgDegree"] = 2.0*faces/cells;
    state.counters["ns/cell"] = benchmark::Counter
    (
        cells,
        benchmark::Counter::kIsIterationInvariantRate
      | benchmark::Counter::kInvert
    );
    state.counters["ns/nnz"] = benchmark::Counter
    (
        nnz,
        benchmark::Counter::kIsIterationInvariantRate
      | benchmark::Counter::kInvert
    );
    state.counters["ns/internal-face"] = benchmark::Counter
    (
        faces,
        benchmark::Counter::kIsIterationInvariantRate
      | benchmark::Counter::kInvert
    );
}

void validateIh1w5Hierarchy(const Ih1w5HierarchyProblem& problem)
{
    if (problem.levels.size() != problem.baseline.matrices().size())
        throw std::runtime_error("W5 hierarchy level count mismatch");
    bool allPassed = true;
    for (std::size_t levelIndex=0; levelIndex<problem.levels.size(); ++levelIndex)
    {
        const auto& level = problem.levels[levelIndex];
        const gamg::GAMGMatrix& ldu = *level.ldu;
        Foam::scalarField reference(ldu.nCells(), 0.0);
        gamg::gaussSeidelSmooth
        (
            reference, ldu, level.naturalSource, 1
        );
        Foam::labelField ownerStarts(ldu.nCells() + 1, 0);
        for (const Foam::label owner : ldu.lowerAddr())
            ++ownerStarts[owner + 1];
        for (Foam::label cell=0; cell<ldu.nCells(); ++cell)
            ownerStarts[cell + 1] += ownerStarts[cell];

        std::vector<Foam::label> w4bPermutation;
        std::vector<Foam::label> w4bStarts;
        std::uint64_t w4bHash = 0;
        for (const auto& variant : level.variants)
        {
            const auto& matrix = variant.matrix;
            bool legal = matrix.newToOld().size()
                == static_cast<std::size_t>(ldu.nCells());
            std::vector<Foam::label> position(ldu.nCells(), -1);
            if (legal)
            {
                for (Foam::label row=0; row<ldu.nCells(); ++row)
                {
                    const Foam::label cell = matrix.newToOld()[row];
                    if (cell < 0 || cell >= ldu.nCells()
                     || position[cell] != -1)
                    {
                        legal = false;
                        break;
                    }
                    position[cell] = row;
                }
            }
            if (legal)
            {
                for (Foam::label owner=0; owner<ldu.nCells() && legal; ++owner)
                    for
                    (
                        Foam::label face=ownerStarts[owner];
                        face<ownerStarts[owner + 1];
                        ++face
                    )
                        if (position[owner] >= position[ldu.upperAddr()[face]])
                        {
                            legal = false;
                            break;
                        }
            }

            Foam::scalarField psi(matrix.nCells(), 0.0);
            matrix.smooth(psi, variant.source, 1, false);
            Foam::scalarField naturalPsi(matrix.nCells());
            bool finite = true;
            for (Foam::label row=0; row<matrix.nCells(); ++row)
            {
                naturalPsi[matrix.newToOld()[row]] = psi[row];
                finite = finite && std::isfinite(psi[row]);
            }
            const bool exact = naturalPsi == reference;
            bool deterministic = variant.deterministic;
            if (variant.name == "W4_B" || variant.name == "W4_EXT8K")
            {
                fwgamg::LevelSetupTiming ignored;
                const fwgamg::Matrix repeated = variant.name == "W4_B"
                    ? fwgamg::Matrix::buildAdaptiveGap
                        (nativeData(ldu), 512, 1024, 2048, &ignored)
                    : fwgamg::Matrix::buildAdaptiveGap
                        (nativeData(ldu), 512, 1024, 8192, &ignored);
                deterministic = deterministic
                    && repeated.newToOld() == matrix.newToOld()
                    && repeated.levelStarts() == matrix.levelStarts();
            }
            if (variant.name == "W4_B")
            {
                w4bPermutation = matrix.newToOld();
                w4bStarts = matrix.levelStarts();
                w4bHash = variant.permutationHash;
            }
            else if (variant.name == "W5")
            {
                const auto& decision = variant.oneShot;
                const std::size_t sampled = std::count_if
                (
                    decision.chunks.begin(), decision.chunks.end(),
                    [](const auto& chunk) { return chunk.sampled; }
                );
                if (decision.decisionMade && sampled != 64)
                    throw std::runtime_error
                    (
                        "W5 hierarchy decision did not use exactly 64 samples"
                    );
                if (!decision.decisionMade
                 && (decision.finalMaxWidth != 2048
                  || decision.permutationHash != w4bHash))
                    throw std::runtime_error
                    (
                        "W5 insufficient-sample fallback is not W4_B"
                    );
            }
            const bool pass = legal && exact && finite && deterministic;
            allPassed = allPassed && pass;
            std::cout << "IH1W5_HIERARCHY_VALIDATION level=" << levelIndex
                << " variant=" << variant.name
                << " cells=" << ldu.nCells()
                << " internalFaces=" << ldu.nFaces()
                << " exact=" << (exact ? "PASS" : "FAIL")
                << " deterministic=" << (deterministic ? "PASS" : "FAIL")
                << " legalKahn=" << (legal ? "PASS" : "FAIL")
                << " finite=" << (finite ? "PASS" : "FAIL")
                << " permutationHash=" << variant.permutationHash << '\n';
            if (!pass)
                throw std::runtime_error("W5 hierarchy correctness failed");
        }
        if (w4bPermutation.empty())
            throw std::runtime_error("W5 hierarchy missing W4_B");
        for (const auto& variant : level.variants)
            if (variant.name == "W5" && !variant.oneShot.decisionMade
             && (variant.matrix.newToOld() != w4bPermutation
              || variant.matrix.levelStarts() != w4bStarts))
                throw std::runtime_error
                (
                    "W5 insufficient-sample permutation differs from W4_B"
                );
    }
    std::cout << "IH1W5_HIERARCHY levels=" << problem.levels.size()
        << " correctness=" << (allPassed ? "PASS" : "FAIL") << '\n';
}


void writeIh1w5HierarchyDiagnostics(const Ih1w5HierarchyProblem& problem)
{
    if (ih1w5HierarchyTraceDirectory.empty()) return;
    const std::filesystem::path directory(ih1w5HierarchyTraceDirectory);
    std::filesystem::create_directories(directory);
    const std::string meshName = safeFileName(benchmarkMeshName);
    std::ofstream summary(directory/(meshName + "_hierarchy.csv"));
    if (!summary)
        throw std::runtime_error("cannot write W5 hierarchy summary CSV");
    summary << "mesh,level,cells,internalFaces,maxReadySizeBefore,"
        << "medianReadySizeBefore,eligibleChunks,eligibleSamples,upperCount,"
        << "decision,processedFractionAtDecision,decisionChunk,switchChunk,"
        << "finalMaxWidth,totalChunks,chunksBeforeSwitch,chunksAfterSwitch,"
        << "permutationHash,w4BPermutationHash,setupMs\n";
    for (std::size_t levelIndex=0; levelIndex<problem.levels.size(); ++levelIndex)
    {
        const auto& level = problem.levels[levelIndex];
        const auto w5 = std::find_if
        (
            level.variants.begin(), level.variants.end(),
            [](const auto& variant) { return variant.name == "W5"; }
        );
        const auto w4b = std::find_if
        (
            level.variants.begin(), level.variants.end(),
            [](const auto& variant) { return variant.name == "W4_B"; }
        );
        if (w5 == level.variants.end() || w4b == level.variants.end())
            throw std::runtime_error("missing W5 hierarchy level variant");
        const auto& diagnostic = w5->oneShot;
        const std::size_t chunks = w5->matrix.levelStarts().size() - 1;
        const char* decision = !diagnostic.decisionMade
            ? "INSUFFICIENT_SAMPLES"
            : diagnostic.expanded ? "EXPAND_8192" : "KEEP_2048";
        std::vector<Foam::label> readySizes;
        readySizes.reserve(diagnostic.chunks.size());
        for (const auto& chunk : diagnostic.chunks)
            readySizes.push_back(chunk.readySize);
        std::sort(readySizes.begin(), readySizes.end());
        const Foam::label maxReady = readySizes.empty() ? 0 : readySizes.back();
        const double medianReady = percentile(readySizes, 0.50);
        const double processedFraction = diagnostic.decisionMade
            ? static_cast<double>(diagnostic.processedCellsAtDecision)
                /w5->matrix.nCells()
            : -1.0;
        const std::size_t eligibleChunks = std::count_if
        (
            diagnostic.chunks.begin(), diagnostic.chunks.end(),
            [](const auto& chunk) { return chunk.eligible; }
        );
        summary << benchmarkMeshName << ',' << levelIndex << ','
            << level.ldu->nCells() << ',' << level.ldu->nFaces() << ','
            << maxReady << ',' << medianReady << ',' << eligibleChunks << ','
            << diagnostic.eligibleSamples << ',' << diagnostic.upperEdgeCount
            << ',' << decision << ',' << processedFraction << ','
            << diagnostic.decisionChunk << ',' << diagnostic.switchChunk << ','
            << diagnostic.finalMaxWidth << ',' << chunks << ','
            << (diagnostic.switchChunk >= 0
                ? diagnostic.switchChunk : static_cast<Foam::label>(chunks))
            << ',' << (diagnostic.switchChunk >= 0
                ? static_cast<Foam::label>(chunks)-diagnostic.switchChunk : 0)
            << ',' << w5->permutationHash << ',' << w4b->permutationHash << ','
            << setupTotalMilliseconds(w5->setup) << '\n';

        std::ofstream chunkFile(directory/(meshName + "_L"
            + std::to_string(levelIndex) + "_W5_chunks.csv"));
        if (!chunkFile)
            throw std::runtime_error("cannot write W5 per-level chunk trace");
        chunkFile << "chunkIndex,readySizeBefore,maxWidthBefore,chosenCut,"
            << "largestGap,processedCellsBefore,eligible,sampled,upperEdge,"
            << "upperEdgeCountAfter,decisionAfterChunk,maxWidthAfter\n";
        for (std::size_t index=0; index<diagnostic.chunks.size(); ++index)
        {
            const auto& chunk = diagnostic.chunks[index];
            chunkFile << index << ',' << chunk.readySize << ','
                << chunk.maxWidthBefore << ',' << chunk.chosenCut << ','
                << chunk.largestGap << ',' << chunk.processedCellsBefore << ','
                << chunk.eligible << ',' << chunk.sampled << ','
                << chunk.upperEdge << ',' << chunk.upperEdgeCountAfter << ','
                << chunk.decisionAfterChunk << ',' << chunk.maxWidthAfter << '\n';
        }
        if (!chunkFile)
            throw std::runtime_error("failed writing W5 per-level chunk trace");
    }
    if (!summary)
        throw std::runtime_error("failed writing W5 hierarchy summary CSV");
}

void printIh1w5HierarchyDiagnostics(const Ih1w5HierarchyProblem& problem)
{
    for (std::size_t levelIndex=0; levelIndex<problem.levels.size(); ++levelIndex)
    {
        const auto& level = problem.levels[levelIndex];
        const auto w5 = std::find_if
        (
            level.variants.begin(), level.variants.end(),
            [](const auto& variant) { return variant.name == "W5"; }
        );
        const auto& decision = w5->oneShot;
        std::vector<Foam::label> readySizes;
        for (const auto& chunk : decision.chunks)
            readySizes.push_back(chunk.readySize);
        std::sort(readySizes.begin(), readySizes.end());
        const char* result = !decision.decisionMade ? "INSUFFICIENT_SAMPLES"
            : decision.expanded ? "EXPAND_8192" : "KEEP_2048";
        std::cout << std::setprecision(12)
            << "IH1W5_HIERARCHY_DECISION mesh=" << benchmarkMeshName
            << " level=" << levelIndex
            << " cells=" << level.ldu->nCells()
            << " internalFaces=" << level.ldu->nFaces()
            << " maxReadySize=" << (readySizes.empty() ? 0 : readySizes.back())
            << " medianReadySize=" << percentile(readySizes, 0.50)
            << " eligibleChunks=" << std::count_if
                (decision.chunks.begin(), decision.chunks.end(),
                 [](const auto& chunk) { return chunk.eligible; })
            << " eligibleSamples=" << decision.eligibleSamples
            << " upperCount=" << decision.upperEdgeCount
            << " decision=" << result << " processedFraction=";
        if (decision.decisionMade)
            std::cout << static_cast<double>(decision.processedCellsAtDecision)
                /w5->matrix.nCells();
        else
            std::cout << "NA";
        std::cout << " decisionChunk=" << decision.decisionChunk
            << " finalMaxWidth=" << decision.finalMaxWidth
            << " permutationHash=" << w5->permutationHash
            << " setupMs=" << setupTotalMilliseconds(w5->setup) << '\n';
    }
}

void prepareIh1w5HierarchyHugePages(const Ih1w5HierarchyProblem& problem)
{
    if (!explicitHugePages) return;
    for (std::size_t levelIndex=0; levelIndex<problem.levels.size(); ++levelIndex)
    {
        const auto& level = problem.levels[levelIndex];
        const std::string prefix = "L" + std::to_string(levelIndex) + '.';
        adviseAndCollapseHugePages(prefix + "LDU.lowerAddr", level.ldu->lowerAddr());
        adviseAndCollapseHugePages(prefix + "LDU.upperAddr", level.ldu->upperAddr());
        adviseAndCollapseHugePages(prefix + "LDU.upper", level.ldu->upper());
        adviseAndCollapseHugePages(prefix + "LDU.diag", level.ldu->diag());
        adviseAndCollapseHugePages(prefix + "LDU.source", level.naturalSource);
        for (const auto& variant : level.variants)
        {
            const std::string variantPrefix = prefix + variant.name + '.';
            adviseAndCollapseHugePages(variantPrefix + "levelStarts", variant.matrix.levelStarts());
            adviseAndCollapseHugePages(variantPrefix + "rowStarts", variant.matrix.rowStarts());
            adviseAndCollapseHugePages(variantPrefix + "cols", variant.matrix.cols());
            adviseAndCollapseHugePages(variantPrefix + "coeffs", variant.matrix.coeffs());
            adviseAndCollapseHugePages(variantPrefix + "diag", variant.matrix.diag());
            adviseAndCollapseHugePages(variantPrefix + "source", variant.source);
        }
    }
    std::cout << std::flush;
}

void registerIh1w5HierarchyBenchmarks(const Ih1w5HierarchyProblem& problem)
{
    for (std::size_t levelIndex=0; levelIndex<problem.levels.size(); ++levelIndex)
    {
        const auto& level = problem.levels[levelIndex];
        const gamg::GAMGMatrix* const ldu = level.ldu;
        const Foam::scalarField* const source = &level.naturalSource;
        const std::string prefix = "GAMGLevel/" + benchmarkMeshName + "/L"
            + (levelIndex < 10 ? "0" : "") + std::to_string(levelIndex) + '/';
        benchmark::RegisterBenchmark
        (
            (prefix + "A_LDU/GS").c_str(),
            [ldu, source](benchmark::State& state)
            {
                Foam::scalarField psi(ldu->nCells(), 0.0);
                if (explicitHugePages)
                    adviseAndCollapseHugePages("W5Hierarchy.LDU.psi", psi, false);
                for (auto unused : state)
                {
                    static_cast<void>(unused);
                    gamg::gaussSeidelSmooth(psi, *ldu, *source, 1);
                    benchmark::DoNotOptimize(psi.data());
                }
                addCounters(state, ldu->nCells(), ldu->nFaces());
                state.counters["setupMs"] = 0.0;
                state.counters["chunks"] = 0.0;
                state.counters["chunkMean"] = 0.0;
                state.counters["chunkP50"] = 0.0;
                state.counters["chunkP90"] = 0.0;
            }
        )->MinTime(0.05);
        for (const auto& variant : level.variants)
        {
            const fwgamg::Matrix* const matrix = &variant.matrix;
            const Foam::scalarField* const variantSource = &variant.source;
            const double setupMs = setupTotalMilliseconds(variant.setup);
            const OrderingDiagnosticStats stats = orderingDiagnosticStats
            (
                variant.matrix, nullptr,
                std::numeric_limits<double>::infinity()
            );
            benchmark::RegisterBenchmark
            (
                (prefix + variant.name + "/GS").c_str(),
                [ldu, matrix, variantSource, setupMs, stats]
                (benchmark::State& state)
                {
                    Foam::scalarField psi(matrix->nCells(), 0.0);
                    if (explicitHugePages)
                        adviseAndCollapseHugePages("W5Hierarchy.IH1.psi", psi, false);
                    for (auto unused : state)
                    {
                        static_cast<void>(unused);
                        matrix->smooth(psi, *variantSource, 1, false);
                        benchmark::DoNotOptimize(psi.data());
                    }
                    addCounters(state, ldu->nCells(), ldu->nFaces());
                    state.counters["setupMs"] = setupMs;
                    state.counters["chunks"] = stats.chunks;
                    state.counters["chunkMean"] = stats.chunkMean;
                    state.counters["chunkP50"] = stats.chunkP50;
                    state.counters["chunkP90"] = stats.chunkP90;
                }
            )->MinTime(0.05);
        }
    }
}

void smoothWithShiftedCoefficients
(
    const fwgamg::Matrix& matrix,
    Foam::scalarField& psi,
    const Foam::scalarField& source,
    const Foam::scalar* const coefficients,
    const Foam::label sweeps
)
{
    if
    (
        !coefficients || psi.size() != static_cast<std::size_t>(matrix.nCells())
     || source.size() != static_cast<std::size_t>(matrix.nCells())
    ) throw std::runtime_error("invalid shifted-coefficient smoother input");
    const Foam::label* const rowStarts = matrix.rowStarts().data();
    const Foam::label* const columns = matrix.cols().data();
    const Foam::scalar* const diagonal = matrix.diag().data();
    const Foam::scalar* const rhs = source.data();
    Foam::scalar* const field = psi.data();
    for (Foam::label sweep=0; sweep<sweeps; ++sweep)
        for (Foam::label row=0; row<matrix.nCells(); ++row)
        {
            Foam::scalar value = rhs[row];
            for
            (
                Foam::label entry=rowStarts[row];
                entry<rowStarts[row + 1];
                ++entry
            )
                value -= coefficients[entry]*field[columns[entry]];
            field[row] = value/diagonal[row];
        }
}

std::uint64_t fnv1a
(
    const std::uint64_t current,
    const void* const data,
    const std::size_t bytes
)
{
    auto hash = current;
    const auto* const values = static_cast<const unsigned char*>(data);
    for (std::size_t index=0; index<bytes; ++index)
    {
        hash ^= values[index];
        hash *= 1099511628211ull;
    }
    return hash;
}

template<class Container>
std::uint64_t hashContainer(std::uint64_t hash, const Container& values)
{
    using Value = typename Container::value_type;
    return fnv1a(hash, values.data(), values.size()*sizeof(Value));
}

struct W4SequenceChunkTrace
{
    Foam::label readySize = 0;
    Foam::label requested = 0;
    Foam::label actual = 0;
    Foam::label firstCell = -1;
    Foam::label lastCell = -1;
    Foam::label gapPosition = -1;
    Foam::label gapValue = 0;
    std::uint64_t membershipHash = 1469598103934665603ull;
};

struct W4SequenceBuildTrace
{
    std::size_t chunkIndex = 0;
    std::size_t sourceSequenceIndex = 0;
    Foam::label readySize = 0;
    Foam::label requested = 0;
    Foam::label actual = 0;
    Foam::label firstCell = -1;
    Foam::label lastCell = -1;
    std::uint64_t membershipHash = 1469598103934665603ull;
};

std::uint64_t hashLabels(const std::vector<Foam::label>& values)
{
    return hashContainer(std::uint64_t(1469598103934665603ull), values);
}

void writeW5IndexingReport(const W5IndexingProblem& problem)
{
    if (w5IndexingReportPath.empty()) return;
    const std::filesystem::path path(w5IndexingReportPath);
    if (!path.parent_path().empty())
        std::filesystem::create_directories(path.parent_path());
    std::ofstream output(path, std::ios::trunc);
    if (!output) throw std::runtime_error
        ("cannot write W5 indexing report: " + path.string());
    output << "mesh,cells,internalFaces,fwChangedPositions,fwChangedFraction,"
        "fwIdentity,w5PermutationHash,naturalToFwHash,fwToNaturalHash,"
        "naturalRowsHash,fwRowsHash,naturalColumnsHash,fwColumnsHash,"
        "rowStartsHash,coefficientsHash,diagonalHash,fwOrderingSetupMs,"
        "w5OrderingSetupMs,"
        "indexTransformSetupMs,maxAbsDifference,bitwiseEqual,validationSweeps\n";
    const double cells = problem.w5.nCells();
    output << benchmarkMeshName << ',' << problem.w5.nCells() << ','
        << problem.w5.nFaces() << ',' << problem.changedFwPositions << ','
        << std::setprecision(17)
        << (cells ? problem.changedFwPositions/cells : 0.0) << ','
        << (problem.changedFwPositions == 0 ? 1 : 0) << ','
        << problem.w5Hash << ',' << problem.naturalToFwHash << ','
        << problem.fwToNaturalHash << ',' << hashLabels(problem.naturalRows)
        << ',' << hashLabels(problem.fwRows) << ','
        << problem.naturalColumnsHash << ',' << problem.fwColumnsHash << ','
        << hashContainer(std::uint64_t(1469598103934665603ull),
                         problem.w5.rowStarts()) << ','
        << hashContainer(std::uint64_t(1469598103934665603ull),
                         problem.w5.coeffs()) << ','
        << hashContainer(std::uint64_t(1469598103934665603ull),
                         problem.w5.diag()) << ','
        << problem.fwIndexingSetupMs << ',' << problem.orderingSetupMs << ','
        << problem.mapSetupMs << ','
        << problem.maxAbsDifference << ',' << (problem.bitwiseEqual ? 1 : 0)
        << ",3\n";
    if (!output) throw std::runtime_error
        ("failed writing W5 indexing report: " + path.string());
}

void prepareW5IndexingHugePages(const W5IndexingProblem& problem)
{
    if (!explicitHugePages) return;
    adviseAndCollapseHugePages("W5Indexing.rowStarts", problem.w5.rowStarts());
    adviseAndCollapseHugePages("W5Indexing.coeffs", problem.w5.coeffs());
    adviseAndCollapseHugePages("W5Indexing.diag", problem.w5.diag());
    adviseAndCollapseHugePages("W5Indexing.naturalRows", problem.naturalRows);
    adviseAndCollapseHugePages("W5Indexing.fwRows", problem.fwRows);
    adviseAndCollapseHugePages
        ("W5Indexing.naturalColumns", problem.naturalColumns);
    adviseAndCollapseHugePages("W5Indexing.fwColumns", problem.fwColumns);
    adviseAndCollapseHugePages
        ("W5Indexing.naturalSource", problem.naturalSource);
    adviseAndCollapseHugePages("W5Indexing.naturalInitialPsi",
                               problem.naturalInitialPsi);
    adviseAndCollapseHugePages("W5Indexing.fwSource", problem.fwSource);
    adviseAndCollapseHugePages("W5Indexing.fwInitialPsi",
                               problem.fwInitialPsi);
}

void registerW5IndexingBenchmarks(const W5IndexingProblem& problem)
{
    const std::string prefix = "GAMGLevel/" + benchmarkMeshName + "/L00/";
    const auto registerOne = [&](const std::string& name,
                                 const bool fwSpace)
    {
        const auto* const rows = fwSpace
            ? &problem.fwRows : &problem.naturalRows;
        const auto* const columns = fwSpace
            ? &problem.fwColumns : &problem.naturalColumns;
        const auto* const source = fwSpace
            ? &problem.fwSource : &problem.naturalSource;
        const auto* const initialPsi = fwSpace
            ? &problem.fwInitialPsi : &problem.naturalInitialPsi;
        benchmark::RegisterBenchmark
        (
            (prefix + name + "/GS").c_str(),
            [&problem, rows, columns, source, initialPsi]
            (benchmark::State& state)
            {
                Foam::scalarField psi = *initialPsi;
                if (explicitHugePages)
                    adviseAndCollapseHugePages("W5Indexing.benchmarkPsi", psi, false);
                for (auto unused : state)
                {
                    static_cast<void>(unused);
                    problem.w5.smoothMappedRows
                    (
                        psi, *source, *rows, *columns, 1, true
                    );
                    benchmark::DoNotOptimize(psi.data());
                }
                addCounters(state, problem.w5.nCells(), problem.w5.nFaces());
                state.counters["orderingSetupMs"] = problem.orderingSetupMs;
                state.counters["indexTransformSetupMs"] = problem.mapSetupMs;
                state.counters["maxAbsDifference"] = problem.maxAbsDifference;
                state.counters["bitwiseEqual"] = problem.bitwiseEqual ? 1.0 : 0.0;
                state.counters["validationSweeps"] = 3.0;
            }
        )->MinTime(0.05);
    };
    registerOne("W5NaturalPsi", false);
    registerOne("W5FwPsi", true);
}

void releaseReadySuccessors
(
    const std::vector<Foam::label>& cells,
    const Foam::labelField& ownerStarts,
    const Foam::labelField& upperAddr,
    std::vector<Foam::label>& predecessors,
    std::set<Foam::label>& ready
)
{
    for (const Foam::label cell : cells)
        for (Foam::label face=ownerStarts[cell];
             face<ownerStarts[cell + 1]; ++face)
            if (--predecessors[upperAddr[face]] == 0)
                ready.insert(upperAddr[face]);
}

smootherTest::IndexKahnOrdering makeReplayOrdering
(
    const Foam::label nCells,
    const Foam::labelField& ownerStarts,
    const Foam::labelField& upperAddr,
    const std::vector<Foam::label>& sizes,
    std::vector<W4SequenceBuildTrace>* const trace
)
{
    if (sizes.empty()) throw std::runtime_error("empty W4 replay size sequence");
    std::vector<Foam::label> predecessors(nCells, 0);
    for (const Foam::label cell : upperAddr) ++predecessors[cell];
    std::set<Foam::label> ready;
    for (Foam::label cell=0; cell<nCells; ++cell)
        if (predecessors[cell] == 0) ready.insert(cell);

    smootherTest::IndexKahnOrdering ordering;
    ordering.levelStarts.push_back(0);
    ordering.newToOld.reserve(nCells);
    std::size_t chunk = 0;
    while (!ready.empty())
    {
        const Foam::label readySize = static_cast<Foam::label>(ready.size());
        const Foam::label requested = sizes[chunk % sizes.size()];
        const Foam::label actual = std::min(requested, readySize);
        std::vector<Foam::label> selected;
        selected.reserve(actual);
        auto position = ready.begin();
        for (Foam::label index=0; index<actual; ++index)
        {
            selected.push_back(*position);
            position = ready.erase(position);
        }
        if (trace)
        {
            W4SequenceBuildTrace entry;
            entry.chunkIndex = chunk;
            entry.sourceSequenceIndex = chunk % sizes.size();
            entry.readySize = readySize;
            entry.requested = requested;
            entry.actual = actual;
            entry.firstCell = selected.front();
            entry.lastCell = selected.back();
            entry.membershipHash = hashLabels(selected);
            trace->push_back(entry);
        }
        ordering.newToOld.insert
        (
            ordering.newToOld.end(), selected.begin(), selected.end()
        );
        ordering.levelStarts.push_back(ordering.newToOld.size());
        releaseReadySuccessors
        (
            selected, ownerStarts, upperAddr, predecessors, ready
        );
        ++chunk;
    }
    if (ordering.newToOld.size() != static_cast<std::size_t>(nCells))
        throw std::runtime_error("W4 sequence replay did not cover all cells");
    ordering.oldToNew.resize(nCells);
    for (Foam::label pos=0; pos<nCells; ++pos)
        ordering.oldToNew[ordering.newToOld[pos]] = pos;
    return ordering;
}

std::pair<smootherTest::IndexKahnOrdering, std::vector<W4SequenceChunkTrace>>
makeW4ReferenceOrdering
(
    const Foam::label nCells,
    const Foam::labelField& ownerStarts,
    const Foam::labelField& upperAddr,
    const Foam::label minWidth,
    const Foam::label maxWidth
)
{
    std::vector<Foam::label> predecessors(nCells, 0);
    for (const Foam::label cell : upperAddr) ++predecessors[cell];
    std::set<Foam::label> ready;
    for (Foam::label cell=0; cell<nCells; ++cell)
        if (predecessors[cell] == 0) ready.insert(cell);
    smootherTest::IndexKahnOrdering ordering;
    std::vector<W4SequenceChunkTrace> trace;
    ordering.levelStarts.push_back(0);
    ordering.newToOld.reserve(nCells);
    while (!ready.empty())
    {
        const std::size_t readySize = ready.size();
        std::size_t chunkSize = std::min
        (
            readySize, static_cast<std::size_t>(maxWidth)
        );
        Foam::label chosenGap = 0;
        if (readySize > static_cast<std::size_t>(minWidth))
        {
            const std::size_t largestCut = std::min
            (
                static_cast<std::size_t>(maxWidth), readySize - 1
            );
            std::vector<Foam::label> candidates;
            candidates.reserve(largestCut + 1);
            auto candidate = ready.begin();
            for (std::size_t index=0; index<=largestCut; ++index, ++candidate)
                candidates.push_back(*candidate);
            chunkSize = minWidth;
            chosenGap = candidates[chunkSize] - candidates[chunkSize - 1];
            for (std::size_t cut=chunkSize + 1; cut<=largestCut; ++cut)
            {
                const Foam::label gap = candidates[cut] - candidates[cut - 1];
                if (gap > chosenGap)
                {
                    chosenGap = gap;
                    chunkSize = cut;
                }
            }
        }
        std::vector<Foam::label> selected;
        selected.reserve(chunkSize);
        auto position = ready.begin();
        for (std::size_t index=0; index<chunkSize; ++index)
        {
            selected.push_back(*position);
            position = ready.erase(position);
        }
        W4SequenceChunkTrace entry;
        entry.readySize = static_cast<Foam::label>(readySize);
        entry.requested = static_cast<Foam::label>(chunkSize);
        entry.actual = static_cast<Foam::label>(chunkSize);
        entry.firstCell = selected.front();
        entry.lastCell = selected.back();
        if (readySize > static_cast<std::size_t>(minWidth))
        {
            // The chosen gap is the one immediately after the selected prefix.
            entry.gapPosition = static_cast<Foam::label>(chunkSize - 1);
            entry.gapValue = chosenGap;
        }
        entry.membershipHash = hashLabels(selected);
        trace.push_back(entry);
        ordering.newToOld.insert
        (
            ordering.newToOld.end(), selected.begin(), selected.end()
        );
        ordering.levelStarts.push_back(ordering.newToOld.size());
        releaseReadySuccessors
        (
            selected, ownerStarts, upperAddr, predecessors, ready
        );
    }
    if (ordering.newToOld.size() != static_cast<std::size_t>(nCells))
        throw std::runtime_error("W4 reference ordering did not cover all cells");
    ordering.oldToNew.resize(nCells);
    for (Foam::label pos=0; pos<nCells; ++pos)
        ordering.oldToNew[ordering.newToOld[pos]] = pos;
    return {std::move(ordering), std::move(trace)};
}

struct W4SequenceProblem
{
    struct Variant
    {
        std::string name;
        std::vector<Foam::label> requestedSizes;
        fwgamg::Matrix matrix;
        Foam::scalarField source;
        fwgamg::LevelSetupTiming setup;
        std::vector<W4SequenceBuildTrace> trace;
        std::uint64_t sourceSequenceHash = 0;
        bool sequenceControl = false;
        bool deterministic = true;
    };

    smootherTest::PolyMeshTopology mesh;
    Foam::lduMatrix fineMatrix;
    gamg::GAMGMatrix ldu;
    Foam::scalarField naturalSource;
    std::vector<std::size_t> naturalWidths;
    std::vector<Variant> variants;
    std::vector<W4SequenceChunkTrace> w4Trace;
    std::vector<Foam::label> sourceSizes;
    bool w4ReplayMatches = false;

    explicit W4SequenceProblem(const std::string& meshDirectory)
    :
        mesh(smootherTest::PolyMeshReader::read(meshDirectory)),
        fineMatrix(harness::makeMatrix(mesh)),
        ldu(gamg::GAMGMatrix::fromLduMatrix(fineMatrix)),
        naturalSource(ldu.nCells()),
        naturalWidths(naturalDependencyWidths(ldu))
    {
        for (Foam::label cell=0; cell<ldu.nCells(); ++cell)
            naturalSource[cell] = 0.75 + std::sin(0.019*cell)
                + 0.2*std::cos(0.071*cell);
        const fwgamg::NativeMatrixData native = nativeData(ldu);
        fwgamg::LevelSetupTiming w4Setup;
        fwgamg::Matrix w4Production = fwgamg::Matrix::buildAdaptiveGap
        (
            native, 512, 1024, 2048, &w4Setup
        );
        Foam::labelField ownerStarts(ldu.nCells() + 1, 0);
        for (const Foam::label owner : ldu.lowerAddr())
            ++ownerStarts[owner + 1];
        for (Foam::label cell=0; cell<ldu.nCells(); ++cell)
            ownerStarts[cell + 1] += ownerStarts[cell];
        auto reference = makeW4ReferenceOrdering
        (
            ldu.nCells(), ownerStarts, ldu.upperAddr(), 512, 2048
        );
        w4ReplayMatches = reference.first.newToOld == w4Production.newToOld()
            && reference.first.levelStarts == w4Production.levelStarts();
        w4Trace = std::move(reference.second);
        sourceSizes.reserve(w4Trace.size());
        for (const auto& item : w4Trace) sourceSizes.push_back(item.actual);
        if (!w4ReplayMatches)
            throw std::runtime_error("W4 trace replay differs from production W4_B");

        const auto addVariant = [&](std::string name,
                                    std::vector<Foam::label> sizes)
        {
            Variant item;
            item.name = std::move(name);
            item.requestedSizes = std::move(sizes);
            item.sequenceControl = true;
            item.sourceSequenceHash = hashLabels(item.requestedSizes);
            const auto scheduleBegin = std::chrono::steady_clock::now();
            smootherTest::IndexKahnOrdering ordering = makeReplayOrdering
            (
                ldu.nCells(), ownerStarts, ldu.upperAddr(),
                item.requestedSizes, nullptr
            );
            const double scheduleSeconds = std::chrono::duration<double>
            (
                std::chrono::steady_clock::now() - scheduleBegin
            ).count();
            const smootherTest::IndexKahnOrdering tracedOrdering =
                makeReplayOrdering
                (
                    ldu.nCells(), ownerStarts, ldu.upperAddr(),
                    item.requestedSizes, &item.trace
                );
            if (tracedOrdering.newToOld != ordering.newToOld
             || tracedOrdering.levelStarts != ordering.levelStarts)
                throw std::runtime_error
                (
                    "traced W4 replay differs from uninstrumented ordering"
                );
            item.matrix = fwgamg::Matrix::buildFromBenchmarkOrdering
            (
                native, std::move(ordering), scheduleSeconds, &item.setup
            );
            item.source.resize(ldu.nCells());
            for (Foam::label row=0; row<ldu.nCells(); ++row)
                item.source[row] = naturalSource[item.matrix.newToOld()[row]];
            variants.push_back(std::move(item));
        };

        std::vector<Foam::label> ascending = sourceSizes;
        std::sort(ascending.begin(), ascending.end());
        std::vector<Foam::label> descending = ascending;
        std::reverse(descending.begin(), descending.end());
        std::vector<Foam::label> shuffled1 = sourceSizes;
        std::vector<Foam::label> shuffled2 = sourceSizes;
        std::vector<Foam::label> shuffled3 = sourceSizes;
        std::mt19937 random1(1), random2(2), random3(3);
        std::shuffle(shuffled1.begin(), shuffled1.end(), random1);
        std::shuffle(shuffled2.begin(), shuffled2.end(), random2);
        std::shuffle(shuffled3.begin(), shuffled3.end(), random3);
        addVariant("W4_SEQUENCE_EXACT", sourceSizes);
        for (const std::size_t quarter : {1u, 2u, 3u})
        {
            std::vector<Foam::label> shifted = sourceSizes;
            const std::size_t offset = quarter*sourceSizes.size()/4;
            std::rotate(shifted.begin(), shifted.begin() + offset, shifted.end());
            addVariant
            (
                "W4_SEQUENCE_SHIFT_Q" + std::to_string(quarter),
                std::move(shifted)
            );
        }
        std::vector<Foam::label> reversed = sourceSizes;
        std::reverse(reversed.begin(), reversed.end());
        addVariant("W4_SEQUENCE_REVERSED", std::move(reversed));
        addVariant("W4_SEQUENCE_SHUFFLE_S1", std::move(shuffled1));
        addVariant("W4_SEQUENCE_SHUFFLE_S2", std::move(shuffled2));
        addVariant("W4_SEQUENCE_SHUFFLE_S3", std::move(shuffled3));
        addVariant("W4_SEQUENCE_SORT_ASC", std::move(ascending));
        addVariant("W4_SEQUENCE_SORT_DESC", std::move(descending));

        auto addBuilt = [&](const std::string& name, fwgamg::Matrix matrix,
                            fwgamg::LevelSetupTiming setup)
        {
            Variant item;
            item.name = name;
            item.matrix = std::move(matrix);
            item.setup = setup;
            item.source.resize(ldu.nCells());
            for (Foam::label row=0; row<ldu.nCells(); ++row)
                item.source[row] = naturalSource[item.matrix.newToOld()[row]];
            variants.push_back(std::move(item));
        };
        for (const Foam::label width : {1024, 1792, 2048, 8192})
        {
            fwgamg::LevelSetupTiming setup;
            fwgamg::Matrix matrix = fwgamg::Matrix::build
            (
                native, width, &setup
            );
            addBuilt
            (
                "W" + std::to_string(width), std::move(matrix), setup
            );
        }
        const bool exactSequenceMatchesW4 =
            variants.front().matrix.newToOld() == w4Production.newToOld()
         && variants.front().matrix.levelStarts() == w4Production.levelStarts();
        if (!exactSequenceMatchesW4)
            throw std::runtime_error
            (
                "W4_SEQUENCE_EXACT permutation differs from W4_B"
            );
        Variant w4Variant;
        w4Variant.name = "W4_B";
        w4Variant.matrix = std::move(w4Production);
        w4Variant.setup = w4Setup;
        w4Variant.source.resize(ldu.nCells());
        for (Foam::label row=0; row<ldu.nCells(); ++row)
            w4Variant.source[row] = naturalSource[w4Variant.matrix.newToOld()[row]];
        variants.push_back(std::move(w4Variant));
    }
};

struct W4SequenceChunkStats
{
    std::size_t chunks = 0;
    double mean = 0;
    double p50 = 0;
    double p90 = 0;
    double min = 0;
    double max = 0;
};

W4SequenceChunkStats w4SequenceChunkStats
(
    const std::vector<W4SequenceBuildTrace>& trace,
    const fwgamg::Matrix* const matrix = nullptr
)
{
    W4SequenceChunkStats stats;
    std::vector<Foam::label> sizes;
    if (!trace.empty())
    {
        sizes.reserve(trace.size());
        for (const auto& item : trace) sizes.push_back(item.actual);
    }
    else if (matrix)
    {
        const auto& starts = matrix->levelStarts();
        sizes.reserve(starts.empty() ? 0 : starts.size() - 1);
        for (std::size_t i=1; i<starts.size(); ++i)
            sizes.push_back(starts[i] - starts[i - 1]);
    }
    if (sizes.empty()) return stats;
    stats.chunks = sizes.size();
    stats.mean = std::accumulate(sizes.begin(), sizes.end(), 0.0)/sizes.size();
    stats.p50 = percentile(sizes, 0.50);
    stats.p90 = percentile(sizes, 0.90);
    stats.min = *std::min_element(sizes.begin(), sizes.end());
    stats.max = *std::max_element(sizes.begin(), sizes.end());
    return stats;
}

std::uint64_t w4SequencePermutationHash(const fwgamg::Matrix& matrix)
{
    auto hash = std::uint64_t(1469598103934665603ull);
    hash = hashContainer(hash, matrix.levelStarts());
    return hashContainer(hash, matrix.newToOld());
}

void validateW4SequenceProblem(const W4SequenceProblem& problem)
{
    if (!problem.w4ReplayMatches)
        throw std::runtime_error("W4_B diagnostic replay mismatched");
    Foam::scalarField reference(problem.ldu.nCells(), 0.0);
    gamg::gaussSeidelSmooth
    (
        reference, problem.ldu, problem.naturalSource, 1
    );
    std::vector<Foam::label> sortedSource = problem.sourceSizes;
    std::sort(sortedSource.begin(), sortedSource.end());
    bool allExact = true;
    bool allDeterministic = true;
    for (const auto& variant : problem.variants)
    {
        Foam::scalarField psi(variant.matrix.nCells(), 0.0);
        variant.matrix.smooth(psi, variant.source, 1, false);
        Foam::scalarField naturalPsi(variant.matrix.nCells());
        for (Foam::label row=0; row<variant.matrix.nCells(); ++row)
            naturalPsi[variant.matrix.newToOld()[row]] = psi[row];
        const bool exact = naturalPsi == reference;
        Foam::labelField ownerStarts(problem.ldu.nCells() + 1, 0);
        for (const Foam::label owner : problem.ldu.lowerAddr())
            ++ownerStarts[owner + 1];
        for (Foam::label cell=0; cell<problem.ldu.nCells(); ++cell)
            ownerStarts[cell + 1] += ownerStarts[cell];
        bool deterministic = true;
        bool sameMultiset = true;
        if (variant.sequenceControl)
        {
            smootherTest::IndexKahnOrdering repeated = makeReplayOrdering
            (
                problem.ldu.nCells(), ownerStarts, problem.ldu.upperAddr(),
                variant.requestedSizes, nullptr
            );
            deterministic = repeated.newToOld == variant.matrix.newToOld()
                && repeated.levelStarts == variant.matrix.levelStarts();
            std::vector<Foam::label> candidate = variant.requestedSizes;
            std::sort(candidate.begin(), candidate.end());
            sameMultiset = variant.requestedSizes.size()
                    == problem.sourceSizes.size()
                && candidate == sortedSource;
        }
        allExact = allExact && exact;
        allDeterministic = allDeterministic && deterministic;
        if (!sameMultiset)
            throw std::runtime_error("W4 replay source multiset changed");
        std::cout << "W4_SEQUENCE_VALIDATION variant=" << variant.name
            << " exact=" << (exact ? "PASS" : "FAIL")
            << " deterministic=" << (deterministic ? "PASS" : "FAIL")
            << " sourceChunks=" << variant.requestedSizes.size()
            << " requestedHash=" << variant.sourceSequenceHash
            << " permutationHash="
            << w4SequencePermutationHash(variant.matrix)
            << " actualChunks=" << variant.trace.size()
            << " actualSizeHash=";
        std::vector<Foam::label> actualSizes;
        actualSizes.reserve(variant.trace.size());
        std::size_t changed = 0;
        for (const auto& item : variant.trace)
        {
            actualSizes.push_back(item.actual);
            changed += item.actual != item.requested;
        }
        std::cout << hashLabels(actualSizes)
            << " clippedFraction="
            << static_cast<double>(changed)/std::max<std::size_t>(1, variant.trace.size())
            << '\n';
    }
    if (!allExact || !allDeterministic)
        throw std::runtime_error("W4 sequence correctness validation failed");
}

void writeW4SequenceTraces(const W4SequenceProblem& problem)
{
    if (w4SequenceTraceDirectory.empty()) return;
    const std::filesystem::path directory(w4SequenceTraceDirectory);
    std::filesystem::create_directories(directory);
    const std::string mesh = safeFileName(benchmarkMeshName);
    const auto w4Path = directory/(mesh + "_W4_B_chunk_trace.csv");
    std::ofstream w4Output(w4Path);
    if (!w4Output) throw std::runtime_error("cannot open W4 trace: " + w4Path.string());
    w4Output << "chunkIndex,readySize,chosenChunkSize,selectedGapPosition,"
        << "selectedGapValue,firstCell,lastCell,membershipHash\n";
    for (std::size_t i=0; i<problem.w4Trace.size(); ++i)
    {
        const auto& item = problem.w4Trace[i];
        w4Output << i << ',' << item.readySize << ',' << item.actual << ','
            << item.gapPosition << ',' << item.gapValue << ','
            << item.firstCell << ',' << item.lastCell << ','
            << item.membershipHash << '\n';
    }
    if (!w4Output) throw std::runtime_error("failed writing W4 trace");
    for (const auto& variant : problem.variants)
    {
        if (variant.trace.empty()) continue;
        const auto path = directory/
        (
            mesh + '_' + safeFileName(variant.name) + "_chunk_trace.csv"
        );
        std::ofstream output(path);
        if (!output) throw std::runtime_error("cannot open replay trace: " + path.string());
        output << "chunkIndex,sourceSequenceIndex,requestedChunk,actualChunk,"
            << "readySize,firstCell,lastCell,membershipHash\n";
        for (const auto& item : variant.trace)
            output << item.chunkIndex << ',' << item.sourceSequenceIndex << ','
                << item.requested << ',' << item.actual << ',' << item.readySize
                << ',' << item.firstCell << ',' << item.lastCell << ','
                << item.membershipHash << '\n';
        if (!output) throw std::runtime_error("failed writing replay trace");
    }
}

void prepareW4SequenceHugePages(const W4SequenceProblem& problem)
{
    if (!explicitHugePages) return;
    adviseAndCollapseHugePages("W4Sequence.LDU.lowerAddr", problem.ldu.lowerAddr());
    adviseAndCollapseHugePages("W4Sequence.LDU.upperAddr", problem.ldu.upperAddr());
    adviseAndCollapseHugePages("W4Sequence.LDU.upper", problem.ldu.upper());
    adviseAndCollapseHugePages("W4Sequence.LDU.diag", problem.ldu.diag());
    adviseAndCollapseHugePages("W4Sequence.LDU.source", problem.naturalSource);
    for (const auto& variant : problem.variants)
    {
        const std::string prefix = "W4Sequence." + variant.name + '.';
        adviseAndCollapseHugePages(prefix + "levelStarts", variant.matrix.levelStarts());
        adviseAndCollapseHugePages(prefix + "rowStarts", variant.matrix.rowStarts());
        adviseAndCollapseHugePages(prefix + "cols", variant.matrix.cols());
        adviseAndCollapseHugePages(prefix + "coeffs", variant.matrix.coeffs());
        adviseAndCollapseHugePages(prefix + "diag", variant.matrix.diag());
        adviseAndCollapseHugePages(prefix + "source", variant.source);
    }
}

void registerW4SequenceBenchmarks(const W4SequenceProblem& problem)
{
    const std::string prefix = "GAMGLevel/" + benchmarkMeshName + "/L00/";
    for (const auto& variant : problem.variants)
    {
        const fwgamg::Matrix* matrix = &variant.matrix;
        const Foam::scalarField* source = &variant.source;
        const double setupMs = setupTotalMilliseconds(variant.setup);
        const W4SequenceChunkStats chunks = w4SequenceChunkStats
        (
            variant.trace, matrix
        );
        benchmark::RegisterBenchmark
        (
            (prefix + variant.name + "/GS").c_str(),
            [matrix, source, setupMs, chunks](benchmark::State& state)
            {
                Foam::scalarField psi(matrix->nCells(), 0.0);
                if (explicitHugePages)
                    adviseAndCollapseHugePages("W4Sequence.psi", psi, false);
                for (auto unused : state)
                {
                    static_cast<void>(unused);
                    matrix->smooth(psi, *source, 1, false);
                    benchmark::DoNotOptimize(psi.data());
                }
                addCounters(state, matrix->nCells(), matrix->nFaces());
                state.counters["setupMs"] = setupMs;
                state.counters["chunks"] = chunks.chunks;
                state.counters["chunkMean"] = chunks.mean;
                state.counters["chunkP50"] = chunks.p50;
                state.counters["chunkP90"] = chunks.p90;
            }
        )->MinTime(0.05);
    }
    const gamg::GAMGMatrix* ldu = &problem.ldu;
    const Foam::scalarField* source = &problem.naturalSource;
    benchmark::RegisterBenchmark
    (
        (prefix + "A_LDU/GS").c_str(),
        [ldu, source](benchmark::State& state)
        {
            Foam::scalarField psi(ldu->nCells(), 0.0);
            for (auto unused : state)
            {
                static_cast<void>(unused);
                gamg::gaussSeidelSmooth(psi, *ldu, *source, 1);
                benchmark::DoNotOptimize(psi.data());
            }
            addCounters(state, ldu->nCells(), ldu->nFaces());
            state.counters["setupMs"] = 0.0;
            state.counters["chunks"] = 0.0;
            state.counters["chunkMean"] = 0.0;
            state.counters["chunkP50"] = 0.0;
            state.counters["chunkP90"] = 0.0;
        }
    )->MinTime(0.05);
}

std::uint64_t coefficientPhaseLayoutHash(const fwgamg::Matrix& matrix)
{
    auto hash = std::uint64_t(1469598103934665603ull);
    hash = hashContainer(hash, matrix.levelStarts());
    hash = hashContainer(hash, matrix.newToOld());
    hash = hashContainer(hash, matrix.oldToNew());
    hash = hashContainer(hash, matrix.rowStarts());
    hash = hashContainer(hash, matrix.outgoingStarts());
    return hashContainer(hash, matrix.cols());
}

void validateCoefficientPhaseProblem(CoefficientPhaseProblem& problem)
{
    static_assert(sizeof(Foam::scalar) == sizeof(double));
    const auto address = [](const void* pointer)
    {
        return reinterpret_cast<std::uintptr_t>(pointer);
    };
    const auto& matrix = problem.matrix;
    const std::uintptr_t coeffAddress = address(matrix.coeffs().data());
    const std::uintptr_t diagAddress = address(matrix.diag().data());
    std::cout << "COEFF_PHASE_BASE mesh=" << benchmarkMeshName
        << " sizeofScalar=" << sizeof(Foam::scalar)
        << " coeffs.data=0x" << std::hex << coeffAddress << std::dec
        << " coeffs.mod64=" << coeffAddress%64
        << " coeffs.phaseElems=" << (coeffAddress%64)/sizeof(Foam::scalar)
        << " diag.data=0x" << std::hex << diagAddress << std::dec
        << " diag.mod64=" << diagAddress%64
        << " diag.phaseElems=" << (diagAddress%64)/sizeof(Foam::scalar)
        << '\n';

    const std::uint64_t layoutHash = coefficientPhaseLayoutHash(matrix);
    const std::uint64_t coeffHash = hashContainer
    (
        std::uint64_t(1469598103934665603ull), matrix.coeffs()
    );
    const std::uintptr_t alignedAddress = address
    (
        problem.shiftedCoefficients.alignedBase()
    );
    if (alignedAddress%64 != 0)
        throw std::runtime_error("shifted coefficient base is not 64B aligned");

    Foam::scalarField reference(matrix.nCells(), 0.0);
    matrix.smooth(reference, problem.source, 1, false);
    bool allExact = true;
    for (std::size_t offset=0; offset<8; ++offset)
    {
        problem.shiftedCoefficients.copyToOffset(offset, matrix.coeffs());
        const Foam::scalar* const shifted =
            problem.shiftedCoefficients.data(offset);
        const std::uintptr_t shiftedAddress = address(shifted);
        const std::size_t actualPhase = (shiftedAddress%64)/sizeof(Foam::scalar);
        if
        (
            shiftedAddress%64 != offset*sizeof(Foam::scalar)
         || actualPhase != offset
         || std::memcmp
            (
                shifted, matrix.coeffs().data(),
                matrix.coeffs().size()*sizeof(Foam::scalar)
            ) != 0
        ) throw std::runtime_error("shifted coefficient address/content check failed");

        Foam::scalarField actual(matrix.nCells(), 0.0);
        smoothWithShiftedCoefficients
        (
            matrix, actual, problem.source, shifted, 1
        );
        const bool exact = std::memcmp
        (
            actual.data(), reference.data(),
            actual.size()*sizeof(Foam::scalar)
        ) == 0;
        allExact = allExact && exact;
        std::cout << "COEFF_PHASE_OFFSET mesh=" << benchmarkMeshName
            << " requestedOffsetElems=" << offset
            << " actualAddress=0x" << std::hex << shiftedAddress << std::dec
            << " actualAddressMod64=" << shiftedAddress%64
            << " actualPhaseElems=" << actualPhase
            << " logicalCoeffHash=0x" << std::hex << coeffHash << std::dec
            << " exact=" << (exact ? "PASS" : "FAIL") << '\n';
    }
    std::cout << "COEFF_PHASE_IDENTITY mesh=" << benchmarkMeshName
        << " permutationRowsRangesAndCoefficients=UNCHANGED"
        << " layoutHash=0x" << std::hex << layoutHash
        << " coefficientHash=0x" << coeffHash << std::dec
        << " baselineVsAllOffsetsExact=" << (allExact ? "PASS" : "FAIL")
        << '\n';
    if (!allExact)
        throw std::runtime_error("shifted coefficient exactness failed");
}

void prepareCoefficientPhaseHugePages(CoefficientPhaseProblem& problem)
{
    if (!explicitHugePages) return;
    adviseAndCollapseHugePages("phase.LDU.lowerAddr", problem.ldu.lowerAddr());
    adviseAndCollapseHugePages("phase.LDU.upperAddr", problem.ldu.upperAddr());
    adviseAndCollapseHugePages("phase.LDU.upper", problem.ldu.upper());
    adviseAndCollapseHugePages("phase.LDU.diag", problem.ldu.diag());
    adviseAndCollapseHugePages("phase.IH1.rowStarts", problem.matrix.rowStarts());
    adviseAndCollapseHugePages("phase.IH1.cols", problem.matrix.cols());
    adviseAndCollapseHugePages("phase.IH1.coeffs", problem.matrix.coeffs());
    adviseAndCollapseHugePages("phase.IH1.diag", problem.matrix.diag());
    adviseAndCollapseHugePages("phase.source", problem.source);
    adviseAndCollapseHugePages("phase.psi", problem.psi, false);
    adviseAndCollapseHugePages
    (
        "phase.shiftedCoeffs",
        problem.shiftedCoefficients.alignedBase(),
        problem.shiftedCoefficients.bytes(),
        true
    );
}

void registerCoefficientPhaseBenchmarks(CoefficientPhaseProblem& problem)
{
    const auto addBenchmark = [&](const std::string& variant, const int offset)
    {
        const std::string name = "GAMGCoeffPhase/" + benchmarkMeshName
            + "/L00/" + variant;
        benchmark::RegisterBenchmark
        (
            name.c_str(),
            [&problem, offset](benchmark::State& state)
            {
                bool prepared = false;
                double copySeconds = 0;
                for (auto unused : state)
                {
                    static_cast<void>(unused);
                    if (!prepared)
                    {
                        state.PauseTiming();
                        const auto begin = std::chrono::steady_clock::now();
                        if (offset >= 0)
                            problem.shiftedCoefficients.copyToOffset
                            (
                                static_cast<std::size_t>(offset),
                                problem.matrix.coeffs()
                            );
                        std::fill(problem.psi.begin(), problem.psi.end(), 0.0);
                        copySeconds = std::chrono::duration<double>
                        (
                            std::chrono::steady_clock::now() - begin
                        ).count();
                        state.ResumeTiming();
                        prepared = true;
                    }
                    if (offset < 0)
                        problem.matrix.smooth
                        (
                            problem.psi, problem.source, 1, false
                        );
                    else
                        smoothWithShiftedCoefficients
                        (
                            problem.matrix, problem.psi, problem.source,
                            problem.shiftedCoefficients.data
                                (static_cast<std::size_t>(offset)),
                            1
                        );
                    benchmark::DoNotOptimize(problem.psi.data());
                }
                addCounters
                (
                    state, problem.matrix.nCells(), problem.matrix.nFaces()
                );
                state.counters["copySetupMs"] = copySeconds*1000.0;
                state.counters["requestedOffsetElems"] = offset;
                const std::uintptr_t phaseAddress = reinterpret_cast<std::uintptr_t>
                (
                    offset < 0 ? problem.matrix.coeffs().data()
                               : problem.shiftedCoefficients.data
                                    (static_cast<std::size_t>(offset))
                );
                state.counters["actualAddressMod64"] = phaseAddress%64;
            }
        )->MinTime(0.05);
    };

    addBenchmark("Production", -1);
    for (int offset=0; offset<8; ++offset)
        addBenchmark("Offset" + std::to_string(offset), offset);
}

void addDependencyCounters
(
    benchmark::State& state,
    const fwgamg::Matrix& schedule,
    const fwgamg::Matrix& naturalLevels
)
{
    const auto maximumLevelWidth = [](const fwgamg::Matrix& matrix)
    {
        std::size_t maximum = 0;
        for
        (
            std::size_t level=0;
            level + 1<matrix.levelStarts().size();
            ++level
        )
        {
            maximum = std::max
            (
                maximum,
                static_cast<std::size_t>
                (
                    matrix.levelStarts()[level + 1]
                  - matrix.levelStarts()[level]
                )
            );
        }
        return maximum;
    };
    const std::size_t dependencyLevels = schedule.levelStarts().size() - 1;
    const std::size_t naturalDependencyLevels =
        naturalLevels.levelStarts().size() - 1;
    state.counters["dependencyLevels"] = dependencyLevels;
    state.counters["naturalDependencyLevels"] = naturalDependencyLevels;
    state.counters["meanNaturalLevelWidth"] =
        static_cast<double>(naturalLevels.nCells())/naturalDependencyLevels;
    state.counters["maxNaturalLevelWidth"] =
        maximumLevelWidth(naturalLevels);
}

void addFocusedDependencyCounters
(
    benchmark::State& state,
    const fwgamg::Matrix& schedule,
    const std::vector<std::size_t>& naturalWidths
)
{
    const std::size_t naturalLevels = naturalWidths.size();
    state.counters["dependencyLevels"] = schedule.levelStarts().size() - 1;
    state.counters["naturalDependencyLevels"] = naturalLevels;
    state.counters["meanNaturalLevelWidth"] =
        static_cast<double>(schedule.nCells())/naturalLevels;
    state.counters["maxNaturalLevelWidth"] =
        *std::max_element(naturalWidths.begin(), naturalWidths.end());
}

void validateIh1w5Focused(const Ih1w5FocusedProblem& problem)
{
    Foam::scalarField reference(problem.ldu.nCells(), 0.0);
    gamg::gaussSeidelSmooth
    (
        reference, problem.ldu, problem.naturalSource, 1
    );
    bool allExact = true;
    bool allDeterministic = true;
    const fwgamg::NativeMatrixData native = nativeData(problem.ldu);
    for (const Ih1w5FocusedProblem::Variant& variant : problem.variants)
    {
        Foam::scalarField psi(variant.matrix.nCells(), 0.0);
        variant.matrix.smooth(psi, variant.source, 1, false);
        Foam::scalarField naturalPsi(variant.matrix.nCells());
        for (Foam::label row=0; row<variant.matrix.nCells(); ++row)
            naturalPsi[variant.matrix.newToOld()[row]] = psi[row];
        const bool exact = naturalPsi == reference;
        bool deterministic = variant.deterministic;
        std::vector<Foam::label> position(variant.matrix.nCells(), -1);
        bool legal = variant.matrix.newToOld().size()
            == static_cast<std::size_t>(variant.matrix.nCells());
        if (legal)
        {
            for (Foam::label row=0; row<variant.matrix.nCells(); ++row)
            {
                const Foam::label cell = variant.matrix.newToOld()[row];
                if (cell < 0 || cell >= variant.matrix.nCells()
                 || position[cell] != -1)
                {
                    legal = false;
                    break;
                }
                position[cell] = row;
            }
        }
        if (legal)
        {
            Foam::labelField ownerStarts(problem.ldu.nCells() + 1, 0);
            for (const Foam::label owner : problem.ldu.lowerAddr())
                ++ownerStarts[owner + 1];
            for (Foam::label cell=0; cell<problem.ldu.nCells(); ++cell)
                ownerStarts[cell + 1] += ownerStarts[cell];
            for (Foam::label cell=0; cell<problem.ldu.nCells() && legal; ++cell)
                for
                (
                    Foam::label face=ownerStarts[cell];
                    face<ownerStarts[cell + 1];
                    ++face
                )
                    if (position[cell] >= position[problem.ldu.upperAddr()[face]])
                    {
                        legal = false;
                        break;
                    }
        }
        if (ih1w4WidthComparison)
        {
            fwgamg::Matrix repeated;
            if (variant.adaptiveGap)
                repeated = fwgamg::Matrix::buildAdaptiveGap
                (
                    native, variant.minWidth, variant.targetWidth,
                    variant.maxWidth
                );
            else
                repeated = fwgamg::Matrix::build(native, variant.width);
            deterministic =
                repeated.newToOld() == variant.matrix.newToOld()
             && repeated.levelStarts() == variant.matrix.levelStarts();
        }
        allExact = allExact && exact;
        allDeterministic = allDeterministic && deterministic;
        std::cout << "GAMG focused width validation variant="
            << variant.name << " exact=" << (exact ? "PASS" : "FAIL")
            << " deterministic="
            << (deterministic ? "PASS" : "FAIL")
            << " legalKahn=" << (legal ? "PASS" : "FAIL")
            << " chunks=" << variant.matrix.levelStarts().size() - 1
            << '\n';
        if (!legal)
            throw std::runtime_error("focused ordering is not a legal Kahn permutation");
    }
    if (!allExact || !allDeterministic)
        throw std::runtime_error("focused width validation failed");
}

void writeIh1w5OneShotDiagnostics(const Ih1w5FocusedProblem& problem)
{
    if (ih1w5OneShotTraceDirectory.empty()) return;
    const Ih1w5FocusedProblem::Variant* adaptive = nullptr;
    for (const auto& variant : problem.variants)
        if (variant.name == "W5") adaptive = &variant;
    if (!adaptive)
        throw std::runtime_error("missing W5 variant diagnostics");

    const std::filesystem::path directory(ih1w5OneShotTraceDirectory);
    std::filesystem::create_directories(directory);
    const std::string meshName = safeFileName
    (
        benchmarkMeshName.empty() ? "mesh" : benchmarkMeshName
    );
    const auto& diagnostics = adaptive->oneShotDiagnostics;
    const std::filesystem::path chunksPath = directory/
        (meshName + "_W5_chunks.csv");
    std::ofstream chunks(chunksPath);
    if (!chunks)
        throw std::runtime_error("cannot open W5 chunk diagnostics");
    chunks << "chunkIndex,readySizeBefore,maxWidthBefore,chosenCut,largestGap,"
        << "processedCellsBefore,observationStarted,eligible,sampled,"
        << "eligibleSample,upperEdge,upperEdgeCountAfter,decisionAfterChunk,"
        << "maxWidthAfter\n";
    for (std::size_t i=0; i<diagnostics.chunks.size(); ++i)
    {
        const auto& row = diagnostics.chunks[i];
        chunks << i << ',' << row.readySize << ',' << row.maxWidthBefore
            << ',' << row.chosenCut << ',' << row.largestGap << ','
            << row.processedCellsBefore << ',' << row.observationStarted
            << ',' << row.eligible << ',' << row.sampled << ','
            << row.eligibleSample << ','
            << row.upperEdge << ',' << row.upperEdgeCountAfter << ','
            << row.decisionAfterChunk << ',' << row.maxWidthAfter << '\n';
    }
    if (!chunks)
        throw std::runtime_error("failed writing W5 chunk diagnostics");

    const std::filesystem::path summaryPath = directory/
        (meshName + "_W5_decision.csv");
    std::ofstream summary(summaryPath);
    if (!summary)
        throw std::runtime_error("cannot open W5 decision diagnostics");
    summary << "mesh,firstEligibleSeen,firstEligibleChunk,"
        << "processedCellsBeforeFirstEligible,readySizeBeforeFirstEligible,"
        << "eligibleSamples,upperCount,upperFraction,decision,decisionChunk,"
        << "processedCellsAtDecision,processedFractionAtDecision,"
        << "readySizeBeforeDecision,switchChunk,finalMaxWidth,totalChunks,"
        << "chunksBeforeSwitch,chunksAfterSwitch,fractionChunksBeforeSwitch,"
        << "fractionChunksAfterSwitch,permutationHash,w4BPermutationHash,"
        << "setupMs\n";
    const char* decision = !diagnostics.decisionMade
        ? "INSUFFICIENT_SAMPLES"
        : (diagnostics.expanded ? "EXPAND_8192" : "KEEP_2048");
    const double upperFraction = diagnostics.eligibleSamples
        ? static_cast<double>(diagnostics.upperEdgeCount)
            / diagnostics.eligibleSamples
        : 0.0;
    summary << benchmarkMeshName << ','
        << diagnostics.firstEligibleSeen << ','
        << diagnostics.firstEligibleChunk << ','
        << diagnostics.processedCellsBeforeFirstEligible << ','
        << diagnostics.readySizeBeforeFirstEligible << ','
        << diagnostics.eligibleSamples << ','
        << diagnostics.upperEdgeCount << ',' << upperFraction << ','
        << decision << ',' << diagnostics.decisionChunk << ','
        << diagnostics.processedCellsAtDecision << ',';
    if (diagnostics.decisionMade)
        summary << static_cast<double>(diagnostics.processedCellsAtDecision)
            / adaptive->matrix.nCells();
    else
        summary << "NA";
    const double totalChunks = diagnostics.chunks.size();
    const double chunksBeforeSwitch = diagnostics.switchChunk >= 0
        ? diagnostics.switchChunk : totalChunks;
    const double chunksAfterSwitch = diagnostics.switchChunk >= 0
        ? totalChunks - diagnostics.switchChunk : 0.0;
    summary << ','
        << diagnostics.readySizeBeforeDecision << ','
        << diagnostics.switchChunk << ',' << diagnostics.finalMaxWidth << ','
        << totalChunks << ',' << chunksBeforeSwitch << ','
        << chunksAfterSwitch << ','
        << (totalChunks ? chunksBeforeSwitch/totalChunks : 0.0) << ','
        << (totalChunks ? chunksAfterSwitch/totalChunks : 0.0) << ','
        << diagnostics.permutationHash << ','
        << adaptive->referencePermutationHash << ','
        << setupTotalMilliseconds(adaptive->setup) << '\n';
    if (!summary)
        throw std::runtime_error("failed writing W5 decision diagnostics");
}

void printIh1w5OneShotDiagnostics(const Ih1w5FocusedProblem& problem)
{
    for (const auto& variant : problem.variants)
    {
        if (variant.name != "W5") continue;
        const auto& d = variant.oneShotDiagnostics;
        const OrderingDiagnosticStats stats = orderingDiagnosticStats
        (
            variant.matrix, nullptr,
            std::numeric_limits<double>::infinity()
        );
        const char* decision = !d.decisionMade
            ? "INSUFFICIENT_SAMPLES"
            : (d.expanded ? "EXPAND_8192" : "KEEP_2048");
        std::cout << std::setprecision(12)
            << "IH1W5_ONESHOT mesh=" << benchmarkMeshName
            << " chunks=" << stats.chunks
            << " chunkMean=" << stats.chunkMean
            << " chunkP50=" << stats.chunkP50
            << " chunkP90=" << stats.chunkP90
            << " firstEligibleSeen=" << d.firstEligibleSeen
            << " firstEligibleChunk=" << d.firstEligibleChunk
            << " processedCellsBeforeFirstEligible="
            << d.processedCellsBeforeFirstEligible
            << " readySizeBeforeFirstEligible="
            << d.readySizeBeforeFirstEligible
            << " eligibleSamples=" << d.eligibleSamples
            << " upperEdgeCount=" << d.upperEdgeCount
            << " upperEdgeFraction="
            << (d.eligibleSamples
                ? static_cast<double>(d.upperEdgeCount)/d.eligibleSamples
                : 0.0)
            << " decision=" << decision
            << " decisionChunk=" << d.decisionChunk
            << " processedCellsAtDecision=" << d.processedCellsAtDecision
            << " processedFractionAtDecision=";
        if (d.decisionMade)
            std::cout << static_cast<double>(d.processedCellsAtDecision)
                / variant.matrix.nCells();
        else
            std::cout << "NA";
        std::cout << " readySizeBeforeDecision=" << d.readySizeBeforeDecision
            << " switchChunk=" << d.switchChunk
            << " finalMaxWidth=" << d.finalMaxWidth
            << " chunksBeforeSwitch="
            << (d.switchChunk >= 0 ? d.switchChunk : stats.chunks)
            << " chunksAfterSwitch="
            << (d.switchChunk >= 0 ? stats.chunks - d.switchChunk : 0)
            << " permutationHash=" << d.permutationHash
            << " w4BPermutationHash=" << variant.referencePermutationHash
            << " setupMs=" << setupTotalMilliseconds(variant.setup)
            << " deterministic=" << (variant.deterministic ? "PASS" : "FAIL")
            << '\n';
    }
}

void writeIh1w5FocusedChunkTraces(const Ih1w5FocusedProblem& problem)
{
    if (ih1w5TraceDirectory.empty()) return;
    const std::filesystem::path directory(ih1w5TraceDirectory);
    std::filesystem::create_directories(directory);
    const std::string meshName = safeFileName
    (
        benchmarkMeshName.empty() ? "mesh" : benchmarkMeshName
    );
    for (const Ih1w5FocusedProblem::Variant& variant : problem.variants)
    {
        if (variant.diagnostics.empty()) continue;
        const std::filesystem::path path = directory/
        (
            meshName + '_' + safeFileName(variant.name) + "_chunks.csv"
        );
        std::ofstream output(path);
        if (!output)
            throw std::runtime_error("cannot open IH1W5 chunk trace: " + path.string());
        output << "chunkIndex,readySize,targetWidth,searchMinWidth,"
            << "searchMaxWidth,chosenChunkSize,largestGap\n";
        for (std::size_t chunk=0; chunk<variant.diagnostics.size(); ++chunk)
        {
            const auto& diagnostic = variant.diagnostics[chunk];
            output << chunk << ',' << diagnostic.readySize << ','
                << diagnostic.targetWidth << ','
                << diagnostic.searchMinWidth << ','
                << diagnostic.searchMaxWidth << ','
                << diagnostic.chosenChunkSize << ','
                << diagnostic.largestGap << '\n';
        }
        if (!output)
            throw std::runtime_error("failed writing IH1W5 chunk trace: " + path.string());
    }
}

void printIh1w5FocusedDiagnostics(const Ih1w5FocusedProblem& problem)
{
    const Ih1w5FocusedProblem::Variant& baseline = problem.variants.front();
    const OrderingDiagnosticStats preliminary = orderingDiagnosticStats
    (
        baseline.matrix, nullptr, std::numeric_limits<double>::infinity()
    );
    const double threshold = preliminary.rowJumpP99;
    std::cout << "IH1W5 ordering diagnostics"
        << " baselineLargeJumpThreshold=" << threshold << '\n'
        << "variant orderingMs setupMs chunks chunkMin chunkP10 "
        << "chunkP50 chunkP90 chunkMean chunkMax targetP10 targetP50 "
        << "targetP90 readyP10 readyP50 readyP90 rowJumpTotal rowP90 "
        << "rowP99 largeJumps deterministic\n";
    for (const Ih1w5FocusedProblem::Variant& variant : problem.variants)
    {
        const auto* diagnostics = variant.diagnostics.empty()
            ? nullptr : &variant.diagnostics;
        const OrderingDiagnosticStats stats = orderingDiagnosticStats
        (
            variant.matrix, diagnostics, threshold
        );
        std::cout << variant.name << ' '
            << 1e3*variant.setup.scheduleSeconds << ' '
            << setupTotalMilliseconds(variant.setup) << ' '
            << stats.chunks << ' ' << stats.chunkMin << ' '
            << stats.chunkP10 << ' ' << stats.chunkP50 << ' '
            << stats.chunkP90 << ' ' << stats.chunkMean << ' '
            << stats.chunkMax << ' ' << stats.targetP10 << ' '
            << stats.targetP50 << ' ' << stats.targetP90 << ' '
            << stats.readyP10 << ' ' << stats.readyP50 << ' '
            << stats.readyP90 << ' ' << stats.rowJumpTotal << ' '
            << stats.rowJumpP90 << ' ' << stats.rowJumpP99 << ' '
            << stats.largeJumps << ' '
            << (variant.deterministic ? "PASS" : "FAIL") << '\n';
    }
}

void prepareIh1w5FocusedHugePages(const Ih1w5FocusedProblem& problem)
{
    if (!explicitHugePages) return;
    adviseAndCollapseHugePages("L0.LDU.lowerAddr", problem.ldu.lowerAddr());
    adviseAndCollapseHugePages("L0.LDU.upperAddr", problem.ldu.upperAddr());
    adviseAndCollapseHugePages("L0.LDU.upper", problem.ldu.upper());
    adviseAndCollapseHugePages("L0.LDU.diag", problem.ldu.diag());
    adviseAndCollapseHugePages("L0.LDU.source", problem.naturalSource);
    for (const Ih1w5FocusedProblem::Variant& variant : problem.variants)
    {
        const std::string prefix = "L0." + variant.name + '.';
        adviseAndCollapseHugePages(prefix + "levelStarts", variant.matrix.levelStarts());
        adviseAndCollapseHugePages(prefix + "rowStarts", variant.matrix.rowStarts());
        adviseAndCollapseHugePages(prefix + "cols", variant.matrix.cols());
        adviseAndCollapseHugePages(prefix + "coeffs", variant.matrix.coeffs());
        adviseAndCollapseHugePages(prefix + "diag", variant.matrix.diag());
        adviseAndCollapseHugePages(prefix + "source", variant.source);
    }
}

void registerIh1w5FocusedBenchmarks(const Ih1w5FocusedProblem& problem)
{
    const std::string prefix = "GAMGLevel/"
        + (benchmarkMeshName.empty() ? std::string() : benchmarkMeshName + '/')
        + "L00/";
    for (const Ih1w5FocusedProblem::Variant& variant : problem.variants)
    {
        const fwgamg::Matrix* const matrix = &variant.matrix;
        const Foam::scalarField* const source = &variant.source;
        const std::vector<std::size_t>* const naturalWidths =
            &problem.naturalWidths;
        const double setupMs = setupTotalMilliseconds(variant.setup);
        const OrderingDiagnosticStats orderingStats = orderingDiagnosticStats
        (
            variant.matrix, nullptr, std::numeric_limits<double>::infinity()
        );
        benchmark::RegisterBenchmark
        (
            (prefix + variant.name + "/GS").c_str(),
            [matrix, source, naturalWidths, setupMs, orderingStats]
            (benchmark::State& state)
            {
                Foam::scalarField psi(matrix->nCells(), 0.0);
                if (explicitHugePages)
                    adviseAndCollapseHugePages("IH1W5.psi", psi, false);
                for (auto unused : state)
                {
                    static_cast<void>(unused);
                    matrix->smooth(psi, *source, 1, false);
                    benchmark::DoNotOptimize(psi.data());
                }
                addCounters(state, matrix->nCells(), matrix->nFaces());
                addFocusedDependencyCounters(state, *matrix, *naturalWidths);
                state.counters["setupMs"] = setupMs;
                state.counters["chunks"] = orderingStats.chunks;
                state.counters["chunkMean"] = orderingStats.chunkMean;
                state.counters["chunkP50"] = orderingStats.chunkP50;
                state.counters["chunkP90"] = orderingStats.chunkP90;
            }
        )->MinTime(0.05);
    }
    const gamg::GAMGMatrix* const ldu = &problem.ldu;
    const Foam::scalarField* const source = &problem.naturalSource;
    benchmark::RegisterBenchmark
    (
        (prefix + "A_LDU/GS").c_str(),
        [ldu, source](benchmark::State& state)
        {
            Foam::scalarField psi(ldu->nCells(), 0.0);
            for (auto unused : state)
            {
                static_cast<void>(unused);
                gamg::gaussSeidelSmooth(psi, *ldu, *source, 1);
                benchmark::DoNotOptimize(psi.data());
            }
            addCounters(state, ldu->nCells(), ldu->nFaces());
            state.counters["setupMs"] = 0.0;
            state.counters["chunks"] = 0.0;
            state.counters["chunkMean"] = 0.0;
            state.counters["chunkP50"] = 0.0;
            state.counters["chunkP90"] = 0.0;
        }
    )->MinTime(0.05);
}

void registerW5NaturalPsiBenchmarks(W5NaturalPsiProblem& problem)
{
    const std::string prefix = "GAMGLevel/"
        + (benchmarkMeshName.empty() ? std::string() : benchmarkMeshName + '/')
        + "L00/";
    const auto registerOne = [&](const std::string& name,
                                 const W5NaturalPsiProblem::StorageKind kind)
    {
        benchmark::RegisterBenchmark
        (
            (prefix + name).c_str(),
            [&problem, kind](benchmark::State& state)
            {
                const double setupMs = problem.ensure(kind);
                Foam::scalarField psi(problem.ldu.nCells(), 0.0);
                if (explicitHugePages)
                    adviseAndCollapseHugePages("W5-natural-psi.iterationPsi",
                                               psi, false);
                for (auto unused : state)
                {
                    static_cast<void>(unused);
                    if (kind == W5NaturalPsiProblem::StorageKind::None)
                        gamg::gaussSeidelSmooth
                        (
                            psi, problem.ldu, problem.source, 1
                        );
                    else if
                    (
                        kind == W5NaturalPsiProblem::StorageKind::PackedPsi
                    )
                        problem.packedMatrix->smooth
                        (
                            psi, problem.packedSource, 1, false
                        );
                    else
                        smootherTest::serialGatherSmooth
                        (
                            psi, problem.source, problem.naturalSchedule, 1
                        );
                    benchmark::DoNotOptimize(psi.data());
                }
                addCounters(state, problem.ldu.nCells(), problem.ldu.nFaces());
                state.counters["setupMs"] = setupMs;
                state.counters["permutationHash"] =
                    static_cast<double>(problem.permutationHash);
            }
        )->MinTime(0.05);
    };

    registerOne("GS_natural_psi",
                W5NaturalPsiProblem::StorageKind::None);
    registerOne("W5_packed_psi",
                W5NaturalPsiProblem::StorageKind::PackedPsi);
    registerOne("W5_natural_psi",
                W5NaturalPsiProblem::StorageKind::NaturalPsi);
}

void registerIh1NaturalProgressionBenchmarks
(
    const Ih1NaturalProgressionProblem& problem
)
{
    const std::string prefix = "GAMGLevel/"
        + (benchmarkMeshName.empty() ? std::string() : benchmarkMeshName + '/')
        + "L00/";
    const gamg::GAMGMatrix* const ldu = &problem.ldu;
    const Foam::scalarField* const source = &problem.source;
    auto gsPsi = std::make_shared<Foam::scalarField>(ldu->nCells(), 0.0);
    if (explicitHugePages)
        adviseAndCollapseHugePages("IH1-natural.GS.psi", *gsPsi, false);
    benchmark::RegisterBenchmark
    (
        (prefix + "GS_natural_psi").c_str(),
        [ldu, source, gsPsi](benchmark::State& state)
        {
            std::fill(gsPsi->begin(), gsPsi->end(), 0.0);
            for (auto unused : state)
            {
                static_cast<void>(unused);
                gamg::gaussSeidelSmooth(*gsPsi, *ldu, *source, 1);
                benchmark::DoNotOptimize(gsPsi->data());
            }
            addCounters(state, ldu->nCells(), ldu->nFaces());
            state.counters["setupMs"] = 0;
        }
    )->MinTime(0.05);

    for (std::size_t index=0; index<problem.variants.size(); ++index)
    {
        const auto& variant = problem.variants[index];
        const std::string name = variant.name;
        const smootherTest::WavefrontSchedule* const schedule =
            &problem.schedules[index];
        auto psi = std::make_shared<Foam::scalarField>(ldu->nCells(), 0.0);
        if (explicitHugePages)
            adviseAndCollapseHugePages("IH1-natural.iterationPsi", *psi, false);
        benchmark::RegisterBenchmark
        (
            (prefix + name + "_natural_psi").c_str(),
            [ldu, source, schedule, psi, variant]
            (benchmark::State& state)
            {
                std::fill(psi->begin(), psi->end(), 0.0);
                for (auto unused : state)
                {
                    static_cast<void>(unused);
                    smootherTest::serialGatherSmooth
                        (*psi, *source, *schedule, 1);
                    benchmark::DoNotOptimize(psi->data());
                }
                addCounters(state, ldu->nCells(), ldu->nFaces());
                state.counters["setupMs"] = variant.setupMs;
                state.counters["chunks"] = variant.chunks;
                state.counters["chunkMean"] = variant.meanChunk;
                state.counters["chunkP50"] = variant.p50Chunk;
                state.counters["chunkP90"] = variant.p90Chunk;
                state.counters["permutationHash"] =
                    static_cast<double>(variant.permutationHash);
            }
        )->MinTime(0.05);
    }

    if (problem.packedW5)
    {
    const auto* const packed = problem.packedW5.get();
    const auto* const packedSource = &problem.packedW5Source;
    const auto packedVariant = problem.packedW5Variant;
    auto packedPsi = std::make_shared<Foam::scalarField>(ldu->nCells(), 0.0);
    if (explicitHugePages)
        adviseAndCollapseHugePages
            ("W5-packed.iterationPsi", *packedPsi, false);
    benchmark::RegisterBenchmark
    (
        (prefix + "W5_packed_psi").c_str(),
        [ldu, packed, packedSource, packedPsi, packedVariant]
        (benchmark::State& state)
        {
            std::fill(packedPsi->begin(), packedPsi->end(), 0.0);
            for (auto unused : state)
            {
                static_cast<void>(unused);
                packed->smooth(*packedPsi, *packedSource, 1, false);
                benchmark::DoNotOptimize(packedPsi->data());
            }
            addCounters(state, ldu->nCells(), ldu->nFaces());
            state.counters["setupMs"] = packedVariant.setupMs;
            state.counters["chunks"] = packedVariant.chunks;
            state.counters["chunkMean"] = packedVariant.meanChunk;
            state.counters["chunkP50"] = packedVariant.p50Chunk;
            state.counters["chunkP90"] = packedVariant.p90Chunk;
            state.counters["permutationHash"] =
                static_cast<double>(packedVariant.permutationHash);
        }
    )->MinTime(0.05);
    }
}

void prepareW5NaturalPsiHugePages(const W5NaturalPsiProblem& problem)
{
    if (!explicitHugePages) return;
    adviseAndCollapseHugePages("W5-natural.LDU.lowerAddr", problem.ldu.lowerAddr());
    adviseAndCollapseHugePages("W5-natural.LDU.upperAddr", problem.ldu.upperAddr());
    adviseAndCollapseHugePages("W5-natural.LDU.upper", problem.ldu.upper());
    adviseAndCollapseHugePages("W5-natural.LDU.diag", problem.ldu.diag());
    adviseAndCollapseHugePages("W5-natural.source", problem.source);
    adviseAndCollapseHugePages("W5-natural.rowStarts",
                               problem.naturalSchedule.rowStarts);
    adviseAndCollapseHugePages("W5-natural.cols",
                               problem.naturalSchedule.cols);
    adviseAndCollapseHugePages("W5-natural.coeffs",
                               problem.naturalSchedule.coeffs);
    adviseAndCollapseHugePages("W5-natural.diag",
                               problem.naturalSchedule.diag);
}

struct ReleaseImpactStats
{
    std::size_t chunks = 0;
    double chunkMean = 0;
    double chunkP50 = 0;
    double chunkP90 = 0;
    std::uint64_t releasedCount = 0;
    std::uint64_t releasedBeforeHead = 0;
    std::uint64_t releasedBelowCut = 0;
    double headChangedPercent = 0;
    double beforeHeadPerChunkWorkMean = 0;
    double beforeHeadPerChunkWorkMedian = 0;
    double beforeHeadFractionMean = 0;
    double beforeHeadFractionMedian = 0;
    double headBackstepP50 = 0;
    double headBackstepP90 = 0;
    double headBackstepP99 = 0;
};

ReleaseImpactStats releaseImpactStats
(
    const std::vector<smootherTest::ReleaseImpactChunkDiagnostic>& diagnostics
)
{
    ReleaseImpactStats result;
    result.chunks = diagnostics.size();
    std::vector<Foam::label> chunkSizes;
    std::vector<Foam::label> backsteps;
    std::vector<double> perChunkWork;
    std::vector<double> releasedFractions;
    chunkSizes.reserve(diagnostics.size());
    backsteps.reserve(diagnostics.size());
    perChunkWork.reserve(diagnostics.size());
    releasedFractions.reserve(diagnostics.size());
    std::size_t changed = 0;
    for (const auto& diagnostic : diagnostics)
    {
        chunkSizes.push_back(diagnostic.chosenChunkSize);
        backsteps.push_back(diagnostic.headBackstep);
        result.releasedCount += diagnostic.releasedCount;
        result.releasedBeforeHead += diagnostic.releasedBeforeHead;
        result.releasedBelowCut += diagnostic.releasedBelowCut;
        changed += diagnostic.headChanged;
        perChunkWork.push_back
        (
            diagnostic.chosenChunkSize
          ? static_cast<double>(diagnostic.releasedBeforeHead)
           /diagnostic.chosenChunkSize
          : 0.0
        );
        releasedFractions.push_back
        (
            diagnostic.releasedCount
          ? static_cast<double>(diagnostic.releasedBeforeHead)
           /diagnostic.releasedCount
          : 0.0
        );
    }
    if (!diagnostics.empty())
    {
        result.chunkMean = std::accumulate
        (
            chunkSizes.begin(), chunkSizes.end(), 0.0
        )/chunkSizes.size();
        result.headChangedPercent = 100.0*changed/diagnostics.size();
        result.beforeHeadPerChunkWorkMean = std::accumulate
        (
            perChunkWork.begin(), perChunkWork.end(), 0.0
        )/perChunkWork.size();
        result.beforeHeadFractionMean = std::accumulate
        (
            releasedFractions.begin(), releasedFractions.end(), 0.0
        )/releasedFractions.size();
    }
    result.chunkP50 = percentile(chunkSizes, 0.50);
    result.chunkP90 = percentile(chunkSizes, 0.90);
    result.beforeHeadPerChunkWorkMedian =
        percentileDouble(perChunkWork, 0.50);
    result.beforeHeadFractionMedian =
        percentileDouble(releasedFractions, 0.50);
    result.headBackstepP50 = percentile(backsteps, 0.50);
    result.headBackstepP90 = percentile(backsteps, 0.90);
    result.headBackstepP99 = percentile(backsteps, 0.99);
    return result;
}

void validateReleaseImpactFocused(const ReleaseImpactFocusedProblem& problem)
{
    Foam::scalarField reference(problem.ldu.nCells(), 0.0);
    gamg::gaussSeidelSmooth
    (
        reference, problem.ldu, problem.naturalSource, 1
    );
    bool allExact = true;
    bool allDeterministic = true;
    for (const ReleaseImpactFocusedProblem::Variant& variant : problem.variants)
    {
        Foam::scalarField psi(variant.matrix.nCells(), 0.0);
        variant.matrix.smooth(psi, variant.source, 1, false);
        Foam::scalarField naturalPsi(variant.matrix.nCells());
        for (Foam::label row=0; row<variant.matrix.nCells(); ++row)
            naturalPsi[variant.matrix.newToOld()[row]] = psi[row];
        const bool exact = naturalPsi == reference;
        allExact = allExact && exact;
        allDeterministic = allDeterministic && variant.deterministic;
        std::cout << "GAMG release-impact validation width="
            << variant.width << " exact=" << (exact ? "PASS" : "FAIL")
            << " deterministic="
            << (variant.deterministic ? "PASS" : "FAIL") << '\n';
    }
    if (!allExact || !allDeterministic)
        throw std::runtime_error("release-impact validation failed");
}

void writeReleaseImpactTraces(const ReleaseImpactFocusedProblem& problem)
{
    if (releaseImpactTraceDirectory.empty()) return;
    const std::filesystem::path directory(releaseImpactTraceDirectory);
    std::filesystem::create_directories(directory);
    const std::string meshName = safeFileName
    (
        benchmarkMeshName.empty() ? "mesh" : benchmarkMeshName
    );
    for (const ReleaseImpactFocusedProblem::Variant& variant : problem.variants)
    {
        const std::filesystem::path path = directory/
        (
            meshName + "_W" + std::to_string(variant.width)
          + "_release_trace.csv"
        );
        std::ofstream output(path);
        if (!output)
            throw std::runtime_error
            (
                "cannot open release-impact trace: " + path.string()
            );
        output << "chunkIndex,chosenChunkSize,headBefore,headAfter,cut,"
            << "releasedCount,releasedBelowCut,releasedBeforeHead,"
            << "headBackstep,headChanged,releasedBeforeHeadPerChunk,"
            << "releasedBeforeHeadFraction\n";
        for (std::size_t chunk=0; chunk<variant.diagnostics.size(); ++chunk)
        {
            const auto& diagnostic = variant.diagnostics[chunk];
            const double perChunk = diagnostic.chosenChunkSize
                ? static_cast<double>(diagnostic.releasedBeforeHead)
                    /diagnostic.chosenChunkSize
                : 0.0;
            const double fraction = diagnostic.releasedCount
                ? static_cast<double>(diagnostic.releasedBeforeHead)
                    /diagnostic.releasedCount
                : 0.0;
            output << chunk << ',' << diagnostic.chosenChunkSize << ','
                << diagnostic.headBefore << ',' << diagnostic.headAfter << ','
                << diagnostic.cut << ',' << diagnostic.releasedCount << ','
                << diagnostic.releasedBelowCut << ','
                << diagnostic.releasedBeforeHead << ','
                << diagnostic.headBackstep << ','
                << static_cast<int>(diagnostic.headChanged) << ','
                << std::setprecision(17) << perChunk << ',' << fraction << '\n';
        }
        if (!output)
            throw std::runtime_error
            (
                "failed writing release-impact trace: " + path.string()
            );
        std::cout << "release-impact trace width=" << variant.width
            << " path=\"" << path.string() << "\" rows="
            << variant.diagnostics.size() << '\n';
    }
}

void printReleaseImpactDiagnostics(const ReleaseImpactFocusedProblem& problem)
{
    std::cout << "Release-impact diagnostics\n"
        << "width setupMs chunks chunkMean chunkP50 chunkP90 releasedCount "
        << "releasedBeforeHead releasedBelowCut headChangedPercent "
        << "beforeHeadPerChunkWorkMean beforeHeadPerChunkWorkMedian "
        << "beforeHeadFractionMean beforeHeadFractionMedian "
        << "headBackstepP50 headBackstepP90 headBackstepP99\n";
    for (const ReleaseImpactFocusedProblem::Variant& variant : problem.variants)
    {
        const ReleaseImpactStats stats = releaseImpactStats(variant.diagnostics);
        std::cout << variant.width << ' '
            << setupTotalMilliseconds(variant.setup) << ' '
            << stats.chunks << ' ' << stats.chunkMean << ' '
            << stats.chunkP50 << ' ' << stats.chunkP90 << ' '
            << stats.releasedCount << ' ' << stats.releasedBeforeHead << ' '
            << stats.releasedBelowCut << ' ' << stats.headChangedPercent << ' '
            << stats.beforeHeadPerChunkWorkMean << ' '
            << stats.beforeHeadPerChunkWorkMedian << ' '
            << stats.beforeHeadFractionMean << ' '
            << stats.beforeHeadFractionMedian << ' '
            << stats.headBackstepP50 << ' ' << stats.headBackstepP90 << ' '
            << stats.headBackstepP99 << '\n';
    }
}

void prepareReleaseImpactHugePages(const ReleaseImpactFocusedProblem& problem)
{
    if (!explicitHugePages) return;
    adviseAndCollapseHugePages("release.LDU.lowerAddr", problem.ldu.lowerAddr());
    adviseAndCollapseHugePages("release.LDU.upperAddr", problem.ldu.upperAddr());
    adviseAndCollapseHugePages("release.LDU.upper", problem.ldu.upper());
    adviseAndCollapseHugePages("release.LDU.diag", problem.ldu.diag());
    adviseAndCollapseHugePages("release.LDU.source", problem.naturalSource);
    for (const ReleaseImpactFocusedProblem::Variant& variant : problem.variants)
    {
        const std::string prefix = "release.W" + std::to_string(variant.width) + '.';
        adviseAndCollapseHugePages(prefix + "levelStarts", variant.matrix.levelStarts());
        adviseAndCollapseHugePages(prefix + "rowStarts", variant.matrix.rowStarts());
        adviseAndCollapseHugePages(prefix + "cols", variant.matrix.cols());
        adviseAndCollapseHugePages(prefix + "coeffs", variant.matrix.coeffs());
        adviseAndCollapseHugePages(prefix + "diag", variant.matrix.diag());
        adviseAndCollapseHugePages(prefix + "source", variant.source);
    }
}

void registerReleaseImpactBenchmarks(const ReleaseImpactFocusedProblem& problem)
{
    const std::string prefix = "GAMGLevel/"
        + (benchmarkMeshName.empty() ? std::string() : benchmarkMeshName + '/')
        + "L00/ReleaseImpact/";
    for (const ReleaseImpactFocusedProblem::Variant& variant : problem.variants)
    {
        const fwgamg::Matrix* const matrix = &variant.matrix;
        const Foam::scalarField* const source = &variant.source;
        const std::vector<std::size_t>* const naturalWidths = &problem.naturalWidths;
        const ReleaseImpactStats stats = releaseImpactStats(variant.diagnostics);
        const double setupMs = setupTotalMilliseconds(variant.setup);
        const Foam::label width = variant.width;
        benchmark::RegisterBenchmark
        (
            (prefix + "W" + std::to_string(width) + "/GS").c_str(),
            [matrix, source, naturalWidths, stats, setupMs]
            (benchmark::State& state)
            {
                Foam::scalarField psi(matrix->nCells(), 0.0);
                if (explicitHugePages)
                    adviseAndCollapseHugePages("release.psi", psi, false);
                for (auto unused : state)
                {
                    static_cast<void>(unused);
                    matrix->smooth(psi, *source, 1, false);
                    benchmark::DoNotOptimize(psi.data());
                }
                addCounters(state, matrix->nCells(), matrix->nFaces());
                addFocusedDependencyCounters(state, *matrix, *naturalWidths);
                state.counters["setupMs"] = setupMs;
                state.counters["chunks"] = stats.chunks;
                state.counters["chunkMean"] = stats.chunkMean;
                state.counters["chunkP50"] = stats.chunkP50;
                state.counters["chunkP90"] = stats.chunkP90;
                state.counters["releasedCount"] = stats.releasedCount;
                state.counters["releasedBeforeHead"] = stats.releasedBeforeHead;
                state.counters["releasedBelowCut"] = stats.releasedBelowCut;
                state.counters["headChangedPercent"] = stats.headChangedPercent;
                state.counters["beforeHeadPerChunkWorkMean"] =
                    stats.beforeHeadPerChunkWorkMean;
                state.counters["beforeHeadPerChunkWorkMedian"] =
                    stats.beforeHeadPerChunkWorkMedian;
                state.counters["beforeHeadFractionMean"] =
                    stats.beforeHeadFractionMean;
                state.counters["beforeHeadFractionMedian"] =
                    stats.beforeHeadFractionMedian;
                state.counters["headBackstepP50"] = stats.headBackstepP50;
                state.counters["headBackstepP90"] = stats.headBackstepP90;
                state.counters["headBackstepP99"] = stats.headBackstepP99;
            }
        )->MinTime(0.05);
    }
}

void validateSmootherProfile(const SmootherProfileProblem& problem)
{
    Foam::scalarField reference(problem.ldu.nCells(), 0.0);
    Foam::scalarField actual(problem.ih1.nCells(), 0.0);
    gamg::gaussSeidelSmooth(reference, problem.ldu, problem.naturalSource, 1);
    problem.ih1.smooth(actual, problem.ih1Source, 1, false);
    Foam::scalarField naturalActual(problem.ih1.nCells());
    for (Foam::label row=0; row<problem.ih1.nCells(); ++row)
        naturalActual[problem.ih1.newToOld()[row]] = actual[row];
    Foam::scalarField originalIh1Result(problem.ldu.nCells(), 0.0);
    smootherTest::serialGatherSmooth
    (
        originalIh1Result, problem.naturalSource, problem.originalIh1, 1
    );
    const bool exact = naturalActual == reference;
    const bool originalExact = originalIh1Result == reference;
    Foam::scalarField oriented(problem.ih1w2.nCells(), 0.0);
    problem.ih1w2.smooth(oriented, problem.ih1w2Source, 1, false);
    Foam::scalarField naturalOriented(problem.ih1w2.nCells());
    for (Foam::label row=0; row<problem.ih1w2.nCells(); ++row)
        naturalOriented[problem.ih1w2.newToOld()[row]] = oriented[row];
    const bool orientedExact = naturalOriented == reference;
    std::cout << "VTune smoother correctness GS=PASS IH1W1024Exact="
        << (exact ? "PASS" : "FAIL") << " OriginalIH1Exact="
        << (originalExact ? "PASS" : "FAIL") << " IH1W2_1024Exact="
        << (orientedExact ? "PASS" : "FAIL") << '\n';
    if (!exact || !originalExact || !orientedExact)
        throw std::runtime_error("VTune smoother correctness failed");
}

void prepareProfileHugePages(const SmootherProfileProblem& problem)
{
    if (!explicitHugePages) return;
    adviseAndCollapseHugePages("profile.LDU.lowerAddr", problem.ldu.lowerAddr());
    adviseAndCollapseHugePages("profile.LDU.upperAddr", problem.ldu.upperAddr());
    adviseAndCollapseHugePages("profile.LDU.upper", problem.ldu.upper());
    adviseAndCollapseHugePages("profile.LDU.diag", problem.ldu.diag());
    adviseAndCollapseHugePages("profile.LDU.source", problem.naturalSource);
    adviseAndCollapseHugePages
    (
        "profile.OriginalIH1.levelStarts", problem.originalIh1.levelStarts
    );
    adviseAndCollapseHugePages
    (
        "profile.OriginalIH1.waveCells", problem.originalIh1.waveCells
    );
    adviseAndCollapseHugePages
    (
        "profile.OriginalIH1.rowStarts", problem.originalIh1.rowStarts
    );
    adviseAndCollapseHugePages
    (
        "profile.OriginalIH1.cols", problem.originalIh1.cols
    );
    adviseAndCollapseHugePages
    (
        "profile.OriginalIH1.coeffs", problem.originalIh1.coeffs
    );
    adviseAndCollapseHugePages
    (
        "profile.OriginalIH1.diag", problem.originalIh1.diag
    );
    adviseAndCollapseHugePages("profile.IH1.rowStarts", problem.ih1.rowStarts());
    adviseAndCollapseHugePages("profile.IH1.cols", problem.ih1.cols());
    adviseAndCollapseHugePages("profile.IH1.coeffs", problem.ih1.coeffs());
    adviseAndCollapseHugePages("profile.IH1.diag", problem.ih1.diag());
    adviseAndCollapseHugePages("profile.IH1.source", problem.ih1Source);
    adviseAndCollapseHugePages
    (
        "profile.IH1W2.rowStarts", problem.ih1w2.rowStarts()
    );
    adviseAndCollapseHugePages("profile.IH1W2.cols", problem.ih1w2.cols());
    adviseAndCollapseHugePages
    (
        "profile.IH1W2.coeffs", problem.ih1w2.coeffs()
    );
    adviseAndCollapseHugePages("profile.IH1W2.diag", problem.ih1w2.diag());
    adviseAndCollapseHugePages("profile.IH1W2.source", problem.ih1w2Source);
    std::cout << std::flush;
}

struct MemoryContextBuffer
{
    std::string name;
    const void* data = nullptr;
    std::size_t bytes = 0;
};

template<class Container>
std::uint64_t reconciliationHash(const Container& values);

void printProcessMemorySnapshot
(
    const std::string& point,
    const std::vector<MemoryContextBuffer>& buffers
)
{
    std::ifstream status("/proc/self/status");
    std::string line;
    std::cout << "MEMORY_SNAPSHOT point=" << point;
    while (std::getline(status, line))
    {
        if (line.rfind("VmSize:", 0) == 0 || line.rfind("VmRSS:", 0) == 0
         || line.rfind("RssAnon:", 0) == 0 || line.rfind("VmData:", 0) == 0
         || line.rfind("VmSwap:", 0) == 0 || line.rfind("Threads:", 0) == 0)
        {
            for (char& c : line) if (c == ' ' || c == '\t') c = '_';
            std::cout << ' ' << line;
        }
    }
    struct rusage usage{};
    if (::getrusage(RUSAGE_SELF, &usage) == 0)
        std::cout << " minorFaults=" << usage.ru_minflt
            << " majorFaults=" << usage.ru_majflt;
    for (const char* path : {"/sys/devices/system/cpu/cpu2/cpufreq/scaling_cur_freq",
                             "/sys/devices/system/cpu/cpu2/cpufreq/cpuinfo_cur_freq"})
    {
        std::ifstream frequency(path);
        std::string value;
        if (frequency >> value)
            std::cout << " " << (std::string(path).find("cpuinfo") != std::string::npos
                ? "cpuInfoFreqKHz=" : "scalingFreqKHz=") << value;
    }
    std::cout << '\n';

    struct MappingSummary
    {
        unsigned long long begin = 0;
        unsigned long long end = 0;
        unsigned long long sizeKb = 0;
        unsigned long long rssKb = 0;
        unsigned long long anonHugeKb = 0;
        unsigned long long coveredBytes = 0;
        std::vector<std::string> kernelPages;
        std::vector<std::string> mmuPages;
        std::vector<std::string> thpEligible;
        std::string vmFlags;
    };
    for (const MemoryContextBuffer& buffer : buffers)
    {
        const auto address = reinterpret_cast<std::uintptr_t>(buffer.data);
        const unsigned long long bufferBegin = address;
        const unsigned long long bufferEnd = bufferBegin + buffer.bytes;
        std::ifstream smaps("/proc/self/smaps");
        std::vector<MappingSummary> mappings;
        MappingSummary current;
        bool haveCurrent = false;
        while (std::getline(smaps, line))
        {
            unsigned long long begin = 0, end = 0;
            char perms[8] = {};
            unsigned long long offset = 0, inode = 0;
            char device[32] = {};
            if (std::sscanf(line.c_str(), "%llx-%llx %7s %llx %31s %llu",
                            &begin, &end, perms, &offset, device, &inode) == 6)
            {
                if (haveCurrent) mappings.push_back(current);
                current = MappingSummary{};
                current.begin = begin;
                current.end = end;
                haveCurrent = true;
                continue;
            }
            if (!haveCurrent) continue;
            const auto parseKb = [&line](const char* key)
            {
                if (line.rfind(key, 0) != 0)
                    return std::numeric_limits<unsigned long long>::max();
                return std::strtoull(line.c_str()+std::strlen(key), nullptr, 10);
            };
            const auto sizeKb = parseKb("Size:");
            const auto rssKb = parseKb("Rss:");
            const auto anonHugeKb = parseKb("AnonHugePages:");
            if (sizeKb != std::numeric_limits<unsigned long long>::max())
                current.sizeKb = sizeKb;
            if (rssKb != std::numeric_limits<unsigned long long>::max())
                current.rssKb = rssKb;
            if (anonHugeKb != std::numeric_limits<unsigned long long>::max())
                current.anonHugeKb = anonHugeKb;
            const auto appendUnique = [&line](const char* key,
                std::vector<std::string>& values)
            {
                if (line.rfind(key, 0) != 0) return;
                const std::string value = line.substr(std::strlen(key));
                if (std::find(values.begin(), values.end(), value) == values.end())
                    values.push_back(value);
            };
            appendUnique("KernelPageSize:", current.kernelPages);
            appendUnique("MMUPageSize:", current.mmuPages);
            appendUnique("THPeligible:", current.thpEligible);
            if (line.rfind("VmFlags:", 0) == 0) current.vmFlags = line.substr(8);
        }
        if (haveCurrent) mappings.push_back(current);

        MappingSummary mapping;
        for (const MappingSummary& part : mappings)
        {
            const unsigned long long overlapBegin =
                std::max<unsigned long long>(bufferBegin, part.begin);
            const unsigned long long overlapEnd =
                std::min<unsigned long long>(bufferEnd, part.end);
            if (overlapBegin >= overlapEnd) continue;
            if (mapping.begin == 0 || part.begin < mapping.begin)
                mapping.begin = part.begin;
            mapping.end = std::max(mapping.end, part.end);
            mapping.coveredBytes += overlapEnd-overlapBegin;
            mapping.sizeKb += part.sizeKb;
            mapping.rssKb += part.rssKb;
            mapping.anonHugeKb += part.anonHugeKb;
            for (const auto& value : part.kernelPages)
                if (std::find(mapping.kernelPages.begin(), mapping.kernelPages.end(), value)
                    == mapping.kernelPages.end()) mapping.kernelPages.push_back(value);
            for (const auto& value : part.mmuPages)
                if (std::find(mapping.mmuPages.begin(), mapping.mmuPages.end(), value)
                    == mapping.mmuPages.end()) mapping.mmuPages.push_back(value);
            for (const auto& value : part.thpEligible)
                if (std::find(mapping.thpEligible.begin(), mapping.thpEligible.end(), value)
                    == mapping.thpEligible.end()) mapping.thpEligible.push_back(value);
            if (mapping.vmFlags.empty()) mapping.vmFlags = part.vmFlags;
        }

        const auto joined = [](const std::vector<std::string>& values)
        {
            std::string result;
            for (const std::string& value : values)
            {
                std::string cleaned = value;
                for (char& c : cleaned) if (c == ' ' || c == '\t') c = '_';
                if (!result.empty()) result += ';';
                result += cleaned;
            }
            return result.empty() ? std::string("NA") : result;
        };

        unsigned long long numaPages = 0, numaNode0 = 0, numaNode1 = 0;
        std::size_t numaMappings = 0;
        std::ifstream numa("/proc/self/numa_maps");
        while (std::getline(numa, line))
        {
            unsigned long long mapBegin = 0;
            if (std::sscanf(line.c_str(), "%llx", &mapBegin) == 1
             && std::any_of(mappings.begin(), mappings.end(),
                [mapBegin, &bufferBegin, &bufferEnd](const MappingSummary& part)
                {
                    return mapBegin == part.begin
                        && mapBegin < bufferEnd && part.end > bufferBegin;
                }))
            {
                ++numaMappings;
                const auto readCount = [&line](const std::string& token)
                {
                    const std::size_t at = line.find(token);
                    if (at == std::string::npos) return 0ull;
                    return std::strtoull(line.c_str()+at+token.size(), nullptr, 10);
                };
                numaPages += readCount(" anon=");
                numaNode0 += readCount(" N0=");
                numaNode1 += readCount(" N1=");
            }
        }
        std::cout << "MEMORY_BUFFER point=" << point
            << " name=" << buffer.name
            << " address=" << buffer.data
            << " bytes=" << buffer.bytes
            << " mod64=" << address%64
            << " mod4096=" << address%4096
            << " mod2M=" << address%(2*1024*1024)
            << " mapBegin=0x" << std::hex << mapping.begin
            << " mapEnd=0x" << mapping.end << std::dec
            << " mapCoveredBytes=" << mapping.coveredBytes
            << " mapSizeKb=" << mapping.sizeKb
            << " mapRssKb=" << mapping.rssKb
            << " anonHugePagesKb=" << mapping.anonHugeKb
            << " kernelPageSizes=" << joined(mapping.kernelPages)
            << " mmuPageSizes=" << joined(mapping.mmuPages)
            << " thpEligible=" << joined(mapping.thpEligible)
            << " vmFlags=" << mapping.vmFlags
            << " numaMappings=" << numaMappings
            << " numaAnonPages=" << numaPages
            << " numaN0Pages=" << numaNode0
            << " numaN1Pages=" << numaNode1 << '\n';
    }
}

template<class Container>
void appendMemoryBuffer
(
    std::vector<MemoryContextBuffer>& result,
    const std::string& name,
    const Container& values
)
{
    if (values.empty()) return;
    result.push_back
    (
        {name, values.data(), values.size()*sizeof(typename Container::value_type)}
    );
}

std::vector<MemoryContextBuffer> profileMemoryBuffers
(
    const SmootherProfileProblem& profile,
    const Foam::scalarField& psi
)
{
    std::vector<MemoryContextBuffer> result;
    appendMemoryBuffer(result, "profile.fine.diag", profile.fineMatrix.diag());
    appendMemoryBuffer(result, "profile.fine.upper", profile.fineMatrix.upper());
    appendMemoryBuffer(result, "profile.fine.lower", profile.fineMatrix.lower());
    appendMemoryBuffer(result, "profile.fine.upperAddr",
                       profile.fineMatrix.lduAddr().upperAddr());
    appendMemoryBuffer(result, "profile.fine.ownerStartAddr",
                       profile.fineMatrix.lduAddr().ownerStartAddr());
    appendMemoryBuffer(result, "profile.ldu.diag", profile.ldu.diag());
    appendMemoryBuffer(result, "profile.ldu.upper", profile.ldu.upper());
    appendMemoryBuffer(result, "profile.ldu.upperAddr", profile.ldu.upperAddr());
    appendMemoryBuffer(result, "profile.ldu.lowerAddr", profile.ldu.lowerAddr());
    appendMemoryBuffer(result, "profile.source", profile.naturalSource);
    appendMemoryBuffer(result, "profile.psi", psi);
    appendMemoryBuffer(result, "profile.IH1.coeffs", profile.originalIh1.coeffs);
    appendMemoryBuffer(result, "profile.IH1.cols", profile.originalIh1.cols);
    appendMemoryBuffer(result, "profile.IH1.waveCells", profile.originalIh1.waveCells);
    return result;
}

std::vector<MemoryContextBuffer> progressionMemoryBuffers
(
    const Ih1NaturalProgressionProblem& progression
)
{
    std::vector<MemoryContextBuffer> result;
    appendMemoryBuffer(result, "progression.fine.diag", progression.fineMatrix.diag());
    appendMemoryBuffer(result, "progression.fine.upper", progression.fineMatrix.upper());
    appendMemoryBuffer(result, "progression.fine.lower", progression.fineMatrix.lower());
    appendMemoryBuffer(result, "progression.fine.upperAddr",
                       progression.fineMatrix.lduAddr().upperAddr());
    appendMemoryBuffer(result, "progression.fine.ownerStartAddr",
                       progression.fineMatrix.lduAddr().ownerStartAddr());
    appendMemoryBuffer(result, "progression.ldu.diag", progression.ldu.diag());
    appendMemoryBuffer(result, "progression.ldu.upper", progression.ldu.upper());
    appendMemoryBuffer(result, "progression.ldu.upperAddr", progression.ldu.upperAddr());
    appendMemoryBuffer(result, "progression.ldu.lowerAddr", progression.ldu.lowerAddr());
    appendMemoryBuffer(result, "progression.source", progression.source);
    return result;
}

std::uintptr_t observedWorkspaceAddress = 0;
std::size_t observedWorkspaceBytes = 0;
void observeGaussSeidelWorkspace(const Foam::scalar* data, std::size_t size)
{
    observedWorkspaceAddress = reinterpret_cast<std::uintptr_t>(data);
    observedWorkspaceBytes = size*sizeof(Foam::scalar);
}

void runMemoryContextExperiment(const std::string& meshDirectory)
{
    const std::string mode = memoryContextMode;
    if (mode != "A" && mode != "B" && mode != "C" && mode != "D" && mode != "E")
        throw std::runtime_error("memory context mode must be A, B, C, D or E");
    if (memoryContextRepetitions < 7)
        throw std::runtime_error("memory context experiment requires >=7 repetitions");
    if (memoryContextExtraPsiBuffers < 0 || memoryContextExtraPsiBuffers > 8)
        throw std::runtime_error("extra psi buffer count must be in [0,8]");
    if (benchmarkMeshName != "Cavity3d_renumbered")
        throw std::runtime_error("memory context experiment is restricted to Cavity3d_renumbered");

    std::unique_ptr<Ih1NaturalProgressionProblem> progression;
    std::unique_ptr<SmootherProfileProblem> profile;
    printProcessMemorySnapshot("before_construction", {});
    const auto currentFixtureBuffers = [&]()
    {
        std::vector<MemoryContextBuffer> result;
        if (profile)
        {
            const auto values = profileMemoryBuffers
                (*profile, Foam::scalarField());
            result.insert(result.end(), values.begin(), values.end());
        }
        if (progression)
        {
            const auto values = progressionMemoryBuffers(*progression);
            result.insert(result.end(), values.begin(), values.end());
        }
        return result;
    };
    const auto constructProgression = [&]()
    {
        progression = std::make_unique<Ih1NaturalProgressionProblem>(meshDirectory);
        printProcessMemorySnapshot("after_progression_construct",
                                  currentFixtureBuffers());
    };
    const auto constructProfile = [&]()
    {
        profile = std::make_unique<SmootherProfileProblem>(meshDirectory);
        printProcessMemorySnapshot("after_profile_construct",
                                  currentFixtureBuffers());
    };

    if (mode == "A") constructProfile();
    else if (mode == "B") { constructProgression(); constructProfile(); }
    else if (mode == "C")
    {
        constructProgression();
        progression.reset();
        printProcessMemorySnapshot("after_progression_destroy", {});
        constructProfile();
    }
    else if (mode == "D") { constructProfile(); constructProgression(); }
    else
    {
        constructProfile();
        constructProgression();
        progression.reset();
        printProcessMemorySnapshot("after_progression_destroy", {});
    }
    if (!profile) throw std::runtime_error("profile fixture was not constructed");

    Foam::scalarField psi(profile->ldu.nCells(), 0.0);
    std::vector<Foam::scalarField> extraPsiBuffers;
    extraPsiBuffers.reserve(memoryContextExtraPsiBuffers);
    for (Foam::label index=0; index<memoryContextExtraPsiBuffers; ++index)
    {
        extraPsiBuffers.emplace_back(profile->ldu.nCells(), 0.0);
        if (explicitHugePages && memoryContextAdviseExtraPsi)
            adviseAndCollapseHugePages
            (
                "memoryContext.extraPsi." + std::to_string(index),
                extraPsiBuffers.back()
            );
    }
    if (explicitHugePages)
    {
        prepareProfileHugePages(*profile);
        adviseAndCollapseHugePages("memoryContext.psi", psi);
        if (progression)
            adviseAndCollapseHugePages("memoryContext.progression.source",
                                       progression->source);
    }

    // Match OpenFOAM's matrix-owned workspace lifetime. Measure its first
    // allocation separately; correctness probes and steady-state timings then
    // reuse the same buffer.
    observedWorkspaceAddress = 0;
    observedWorkspaceBytes = 0;
    const auto workspaceAllocationBegin = std::chrono::steady_clock::now();
    Foam::scalarField& reusableWorkspace =
        profile->ldu.work(profile->ldu.nCells());
    const double workspaceAllocationMs =
        1000.0*std::chrono::duration<double>
        (std::chrono::steady_clock::now()-workspaceAllocationBegin).count();
    observeGaussSeidelWorkspace
    (
        reusableWorkspace.data(), reusableWorkspace.size()
    );
    {
    Foam::scalarField checkGs1(profile->ldu.nCells(), 0.0);
    Foam::scalarField checkIh1_1(profile->ldu.nCells(), 0.0);
    Foam::scalarField checkGs4(profile->ldu.nCells(), 0.0);
    Foam::scalarField checkGsLocal4(profile->ldu.nCells(), 0.0);
    Foam::scalarField checkIh1_4(profile->ldu.nCells(), 0.0);
    gamg::setGaussSeidelWorkspaceObserver(&observeGaussSeidelWorkspace);
    gamg::gaussSeidelSmooth(checkGs1, profile->ldu, profile->naturalSource, 1);
    gamg::setGaussSeidelWorkspaceObserver(nullptr);
    Foam::scalarField checkGsLocal1(profile->ldu.nCells(), 0.0);
    gamg::gaussSeidelSmoothLocalWorkspace
        (checkGsLocal1, profile->ldu, profile->naturalSource, 1);
    smootherTest::serialGatherSmooth
        (checkIh1_1, profile->naturalSource, profile->originalIh1, 1);
    gamg::gaussSeidelSmooth(checkGs4, profile->ldu, profile->naturalSource, 4);
    gamg::gaussSeidelSmoothLocalWorkspace
        (checkGsLocal4, profile->ldu, profile->naturalSource, 4);
    smootherTest::serialGatherSmooth
        (checkIh1_4, profile->naturalSource, profile->originalIh1, 4);
    if (std::memcmp(checkGs1.data(), checkIh1_1.data(),
                    checkGs1.size()*sizeof(Foam::scalar)) != 0
     || std::memcmp(checkGs1.data(), checkGsLocal1.data(),
                    checkGs1.size()*sizeof(Foam::scalar)) != 0
     || std::memcmp(checkGs4.data(), checkIh1_4.data(),
                    checkGs4.size()*sizeof(Foam::scalar)) != 0
     || std::memcmp(checkGs4.data(), checkGsLocal4.data(),
                    checkGs4.size()*sizeof(Foam::scalar)) != 0)
        throw std::runtime_error("memory-context exact correctness check failed");
    }
    std::cout << "GS_WORKSPACE_PROBE address=0x" << std::hex
        << observedWorkspaceAddress << std::dec
        << " bytes=" << observedWorkspaceBytes
        << " mod64=" << observedWorkspaceAddress%64
        << " mod4096=" << observedWorkspaceAddress%4096
        << " mod2M=" << observedWorkspaceAddress%(2*1024*1024)
        << " semantics=matrix_owned_reused_bPrime\n";
    std::cout << std::setprecision(10)
        << "GS_WORKSPACE_INITIAL_ALLOCATION ms=" << workspaceAllocationMs
        << " bytes=" << observedWorkspaceBytes
        << " lifetime=GAMGMatrix\n";
    std::cout << "MEMORY_CONTEXT_CORRECTNESS mode=" << mode
        << " GSvsIH1_1s=PASS GSvsIH1_4s=PASS\n";

    std::vector<MemoryContextBuffer> buffers =
        profileMemoryBuffers(*profile, psi);
    for (std::size_t index=0; index<extraPsiBuffers.size(); ++index)
        appendMemoryBuffer(buffers,
            "memoryContext.extraPsi." + std::to_string(index),
            extraPsiBuffers[index]);
    buffers.push_back
    (
        {"GS.bPrime.matrix_owned_workspace",
         reinterpret_cast<const void*>(observedWorkspaceAddress),
         observedWorkspaceBytes}
    );
    if (progression)
    {
        const auto extra = progressionMemoryBuffers(*progression);
        buffers.insert(buffers.end(), extra.begin(), extra.end());
    }
    printProcessMemorySnapshot("immediately_before_timing", buffers);

    constexpr Foam::label measuredSweeps = 128;
    constexpr Foam::label warmupSweeps = 4;
    const auto gs = [&](Foam::scalarField& psi)
    {
        gamg::gaussSeidelSmooth(psi, profile->ldu, profile->naturalSource, 1);
    };
    const auto gsLocal = [&](Foam::scalarField& psi)
    {
        gamg::gaussSeidelSmoothLocalWorkspace
            (psi, profile->ldu, profile->naturalSource, 1);
    };
    const auto ih1 = [&](Foam::scalarField& psi)
    {
        smootherTest::serialGatherSmooth
            (psi, profile->naturalSource, profile->originalIh1, 1);
    };
    struct Sample { double seconds = 0; double checksum = 0; };
    std::vector<Sample> gsSamples, gsLocalSamples, ih1Samples;
    gsSamples.reserve(memoryContextRepetitions);
    gsLocalSamples.reserve(memoryContextRepetitions);
    ih1Samples.reserve(memoryContextRepetitions);
    std::mt19937 rng(2026101200u + static_cast<unsigned>(mode[0]));
    for (Foam::label rep=0; rep<memoryContextRepetitions; ++rep)
    {
        std::array<int, 3> order{{0, 1, 2}};
        std::shuffle(order.begin(), order.end(), rng);
        const auto measure = [&](const char* solver, Foam::scalarField& psi,
                                 const auto& smooth)
        {
            std::fill(psi.begin(), psi.end(), 0.0);
            for (Foam::label sweep=0; sweep<warmupSweeps; ++sweep) smooth(psi);
            std::fill(psi.begin(), psi.end(), 0.0);
            struct rusage faultsBefore{};
            ::getrusage(RUSAGE_SELF, &faultsBefore);
            const auto begin = std::chrono::steady_clock::now();
            for (Foam::label sweep=0; sweep<measuredSweeps; ++sweep) smooth(psi);
            const auto end = std::chrono::steady_clock::now();
            const double seconds = std::chrono::duration<double>(end-begin).count();
            struct rusage faultsAfter{};
            ::getrusage(RUSAGE_SELF, &faultsAfter);
            double checksum = 0;
            for (const Foam::scalar value : psi) checksum += value;
            std::cout << std::setprecision(17)
                << "MEMORY_CONTEXT_SAMPLE mode=" << mode
                << " rep=" << (rep+1) << " solver=" << solver
                << " order=" << order[0] << "," << order[1] << "," << order[2]
                << " sweeps=" << measuredSweeps
                << " invocations=" << measuredSweeps
                << " warmupSweeps=" << warmupSweeps
                << " elapsed=" << seconds
                << " msPerSweep=" << 1000.0*seconds/measuredSweeps
                << " minorFaultDelta="
                << (faultsAfter.ru_minflt-faultsBefore.ru_minflt)
                << " majorFaultDelta="
                << (faultsAfter.ru_majflt-faultsBefore.ru_majflt)
                << " checksum=" << checksum << '\n';
            return Sample{seconds, checksum};
        };
        Sample gsSample, gsLocalSample, ih1Sample;
        for (const int item : order)
        {
            if (item == 0)
                gsSample = measure("GS_OpenFOAMWorkspace", psi, gs);
            else if (item == 1)
                gsLocalSample = measure("GS_LocalAllocation", psi, gsLocal);
            else
                ih1Sample = measure("OriginalIH1", psi, ih1);
        }
        if (gsSample.checksum != ih1Sample.checksum
         || gsLocalSample.checksum != ih1Sample.checksum)
            throw std::runtime_error("sample final GS/IH1 checksums differ");
        gsSamples.push_back(gsSample);
        gsLocalSamples.push_back(gsLocalSample);
        ih1Samples.push_back(ih1Sample);
    }
    printProcessMemorySnapshot("immediately_after_timing", buffers);
    const auto summarize = [&](const char* solver, const std::vector<Sample>& samples)
    {
        std::vector<double> values;
        double mean = 0;
        for (const Sample& sample : samples)
        {
            values.push_back(1000.0*sample.seconds/measuredSweeps);
            mean += values.back();
        }
        mean /= values.size();
        const double variance = std::accumulate(values.begin(), values.end(), 0.0,
            [mean](double sum, double value) { return sum+(value-mean)*(value-mean); })
            / values.size();
        std::sort(values.begin(), values.end());
        const double median = values[values.size()/2];
        std::cout << std::setprecision(10)
            << "MEMORY_CONTEXT_SUMMARY mode=" << mode << " solver=" << solver
            << " reps=" << values.size() << " medianMs=" << median
            << " meanMs=" << mean << " cvPercent="
            << 100.0*std::sqrt(variance)/mean
            << " samplesMs=";
        for (std::size_t i=0; i<values.size(); ++i)
            std::cout << (i ? ";" : "") << values[i];
        std::cout << '\n';
    };
    summarize("GS_OpenFOAMWorkspace", gsSamples);
    summarize("GS_LocalAllocation", gsLocalSamples);
    summarize("OriginalIH1", ih1Samples);
    if (progression)
        std::cout << "MEMORY_CONTEXT_RETAINED_CHECK mode=" << mode
            << " progressionCells=" << progression->ldu.nCells()
            << " progressionDiagHash=" << reconciliationHash(progression->ldu.diag())
            << " progressionSourceHash=" << reconciliationHash(progression->source)
            << " aliveThroughTiming=PASS\n";
    std::cout << "MEMORY_CONTEXT_MODE mode=" << mode
        << " constructionOrder="
        << (mode == "A" ? "profile_only" : mode == "B" ? "progression_then_profile_retain" :
            mode == "C" ? "progression_construct_destroy_then_profile" :
            mode == "D" ? "profile_then_progression_retain" :
            "profile_then_progression_construct_destroy_before_timing")
        << " explicitTHP=" << (explicitHugePages ? "yes" : "no")
        << " extraPsiBuffers=" << extraPsiBuffers.size()
        << " extraPsiTHP=" << (memoryContextAdviseExtraPsi ? "yes" : "no")
        << '\n';
}

template<class Container>
bool sameContents(const Container& left, const Container& right)
{
    return left.size() == right.size()
        && std::equal(left.begin(), left.end(), right.begin());
}

template<class Container>
std::uint64_t reconciliationHash(const Container& values)
{
    return hashContainer(1469598103934665603ull, values);
}

template<class Container>
void printReconciliationBuffer
(
    const std::string& fixture,
    const std::string& field,
    const Container& values
)
{
    const auto address = reinterpret_cast<std::uintptr_t>(values.data());
    std::cout << "FIXTURE_BUFFER fixture=" << fixture
        << " field=" << field
        << " size=" << values.size()
        << " address=" << reinterpret_cast<const void*>(values.data())
        << " mod64=" << address%64
        << " mod4096=" << address%4096
        << " hash=" << reconciliationHash(values) << '\n';
}

bool identicalFixtureInputs
(
    const Ih1NaturalProgressionProblem& progression,
    const SmootherProfileProblem& profile
)
{
    if (progression.mesh.nCells != profile.mesh.nCells
     || progression.mesh.nFaces != profile.mesh.nFaces
     || !sameContents(progression.mesh.owner, profile.mesh.owner)
     || !sameContents(progression.mesh.neighbour, profile.mesh.neighbour)
     || !sameContents(progression.fineMatrix.lduAddr().ownerStartAddr(),
                      profile.fineMatrix.lduAddr().ownerStartAddr())
     || !sameContents(progression.fineMatrix.lduAddr().upperAddr(),
                      profile.fineMatrix.lduAddr().upperAddr())
     || !sameContents(progression.fineMatrix.diag(), profile.fineMatrix.diag())
     || !sameContents(progression.fineMatrix.upper(), profile.fineMatrix.upper())
     || !sameContents(progression.fineMatrix.lower(), profile.fineMatrix.lower())
     || !sameContents(progression.ldu.lowerAddr(), profile.ldu.lowerAddr())
     || !sameContents(progression.ldu.upperAddr(), profile.ldu.upperAddr())
     || !sameContents(progression.ldu.ownerStartAddr(),
                      profile.ldu.ownerStartAddr())
     || !sameContents(progression.ldu.diag(), profile.ldu.diag())
     || !sameContents(progression.ldu.upper(), profile.ldu.upper())
     || !sameContents(progression.source, profile.naturalSource)
     || progression.schedules.empty()
     || !sameContents(progression.schedules.front().levelStarts,
                      profile.originalIh1.levelStarts)
     || !sameContents(progression.schedules.front().waveCells,
                      profile.originalIh1.waveCells)
     || !sameContents(progression.schedules.front().rowStarts,
                      profile.originalIh1.rowStarts)
     || !sameContents(progression.schedules.front().cols,
                      profile.originalIh1.cols)
     || !sameContents(progression.schedules.front().coeffs,
                      profile.originalIh1.coeffs)
     || !sameContents(progression.schedules.front().diag,
                      profile.originalIh1.diag))
        return false;
    return true;
}

template<class Smooth>
void registerFixtureReconciliationPair
(
    const std::string& fixture,
    const std::string& solver,
    const std::shared_ptr<Foam::scalarField>& psi,
    Smooth smooth
)
{
    const std::string root = "GAMGFixture/" + benchmarkMeshName + '/'
        + fixture + '/' + solver + '/';
    const Foam::label measuredSweeps = 128;
    const Foam::label warmupSweeps = 4;
    const auto resetAndWarm = [psi, smooth, warmupSweeps]()
    {
        std::fill(psi->begin(), psi->end(), 0.0);
        for (Foam::label sweep=0; sweep<warmupSweeps; ++sweep)
            smooth(*psi);
        std::fill(psi->begin(), psi->end(), 0.0);
    };

    benchmark::RegisterBenchmark
    (
        (root + "main_loop").c_str(),
        [psi, resetAndWarm, smooth, measuredSweeps]
        (benchmark::State& state)
        {
            state.PauseTiming();
            resetAndWarm();
            state.ResumeTiming();
            for (auto unused : state)
            {
                static_cast<void>(unused);
                const auto begin = std::chrono::steady_clock::now();
                for (Foam::label sweep=0; sweep<measuredSweeps; ++sweep)
                    smooth(*psi);
                const double elapsed = std::chrono::duration<double>
                (
                    std::chrono::steady_clock::now() - begin
                ).count();
                benchmark::DoNotOptimize(psi->data());
                state.counters["mainMsPerSweep"] =
                    1000.0*elapsed/measuredSweeps;
            }
            state.PauseTiming();
            state.counters["sweepsPerSample"] = measuredSweeps;
            state.counters["callsPerSweep"] = 1;
            state.counters["finalChecksum"] = std::accumulate
                (psi->begin(), psi->end(), 0.0);
        }
        )->Iterations(1)->UseRealTime();

    benchmark::RegisterBenchmark
    (
        (root + "roi_loop").c_str(),
        [fixture, solver, psi, resetAndWarm, smooth, measuredSweeps,
         warmupSweeps](benchmark::State& state)
        {
            state.PauseTiming();
            resetAndWarm();
            state.ResumeTiming();
            double measuredElapsed = 0.0;
            for (auto unused : state)
            {
                static_cast<void>(unused);
                const auto begin = std::chrono::steady_clock::now();
#ifdef HAVE_ITTNOTIFY
                __itt_resume();
#endif
                for (Foam::label sweep=0; sweep<measuredSweeps; ++sweep)
                    smooth(*psi);
#ifdef HAVE_ITTNOTIFY
                __itt_pause();
#endif
                const double elapsed = std::chrono::duration<double>
                (
                    std::chrono::steady_clock::now() - begin
                ).count();
                measuredElapsed = elapsed;
                state.counters["roiMsPerSweep"] =
                    1000.0*elapsed/measuredSweeps;
            }
            state.PauseTiming();
            const double checksum = std::accumulate
                (psi->begin(), psi->end(), 0.0);
            state.counters["sweepsPerSample"] = measuredSweeps;
            state.counters["callsPerSweep"] = 1;
            state.counters["finalChecksum"] = checksum;
            std::cout << std::setprecision(17)
                << "FIXTURE_RECONCILIATION_SAMPLE fixture=" << fixture
                << " solver=" << solver << " path=roi_loop"
                << " sweeps=" << measuredSweeps
                << " invocations=" << measuredSweeps
                << " warmupSweeps=" << warmupSweeps
                << " elapsed=" << measuredElapsed
                << " msPerSweep=" << 1000.0*measuredElapsed/measuredSweeps
                << " checksum=" << checksum << '\n';
        }
        )->Iterations(1)->UseRealTime();
}

void runFixtureReconciliation
(
    const std::string& meshDirectory,
    const SmootherProfileProblem& profile,
    const Ih1NaturalProgressionProblem& progression
)
{
    const bool identical = identicalFixtureInputs(progression, profile);
    if (!identical)
        throw std::runtime_error("benchmark fixtures have different input arrays");
    std::cout << "FIXTURE_RECONCILIATION_INPUTS"
        << " cells=" << progression.ldu.nCells()
        << " faces=" << progression.ldu.nFaces()
        << " ownerHash=" << reconciliationHash(progression.mesh.owner)
        << " neighbourHash=" << reconciliationHash(progression.mesh.neighbour)
        << " ownerStartHash="
        << reconciliationHash(progression.ldu.ownerStartAddr())
        << " upperAddressHash="
        << reconciliationHash(progression.ldu.upperAddr())
        << " lowerAddressHash="
        << reconciliationHash(progression.ldu.lowerAddr())
        << " diagHash=" << reconciliationHash(progression.ldu.diag())
        << " upperCoeffHash=" << reconciliationHash(progression.ldu.upper())
        << " sourceHash=" << reconciliationHash(progression.source)
        << " originalPermutationHash="
        << hashLabels(progression.schedules.front().waveCells)
        << " scheduleColsHash="
        << reconciliationHash(progression.schedules.front().cols)
        << " scheduleCoeffHash="
        << reconciliationHash(progression.schedules.front().coeffs)
        << " elementwiseEqual=PASS\n";

    const auto printFixture = [](const std::string& name,
        const gamg::GAMGMatrix& ldu, const Foam::scalarField& source,
        const smootherTest::WavefrontSchedule& schedule)
    {
        printReconciliationBuffer(name, "ldu.lowerAddr", ldu.lowerAddr());
        printReconciliationBuffer(name, "ldu.upperAddr", ldu.upperAddr());
        printReconciliationBuffer(name, "ldu.ownerStart", ldu.ownerStartAddr());
        printReconciliationBuffer(name, "ldu.diag", ldu.diag());
        printReconciliationBuffer(name, "ldu.upper", ldu.upper());
        printReconciliationBuffer(name, "source", source);
        printReconciliationBuffer(name, "schedule.waveCells", schedule.waveCells);
        printReconciliationBuffer(name, "schedule.rowStarts", schedule.rowStarts);
        printReconciliationBuffer(name, "schedule.cols", schedule.cols);
        printReconciliationBuffer(name, "schedule.coeffs", schedule.coeffs);
        printReconciliationBuffer(name, "schedule.diag", schedule.diag);
    };
    printFixture("progression", progression.ldu, progression.source,
                 progression.schedules.front());
    printFixture("profile", profile.ldu, profile.naturalSource,
                 profile.originalIh1);

    Foam::scalarField gsOneP(progression.ldu.nCells(), 0.0);
    Foam::scalarField ih1OneP(progression.ldu.nCells(), 0.0);
    Foam::scalarField gsOneS(profile.ldu.nCells(), 0.0);
    Foam::scalarField ih1OneS(profile.ldu.nCells(), 0.0);
    gamg::gaussSeidelSmooth(gsOneP, progression.ldu, progression.source, 1);
    smootherTest::serialGatherSmooth
        (ih1OneP, progression.source, progression.schedules.front(), 1);
    gamg::gaussSeidelSmooth(gsOneS, profile.ldu, profile.naturalSource, 1);
    smootherTest::serialGatherSmooth
        (ih1OneS, profile.naturalSource, profile.originalIh1, 1);
    if (std::memcmp(gsOneP.data(), ih1OneP.data(),
                    gsOneP.size()*sizeof(Foam::scalar)) != 0
     || std::memcmp(gsOneS.data(), ih1OneS.data(),
                    gsOneS.size()*sizeof(Foam::scalar)) != 0
     || std::memcmp(gsOneP.data(), gsOneS.data(),
                    gsOneP.size()*sizeof(Foam::scalar)) != 0)
        throw std::runtime_error("fixture reconciliation one-sweep validation failed");
    Foam::scalarField gsFourP(progression.ldu.nCells(), 0.0);
    Foam::scalarField ih1FourP(progression.ldu.nCells(), 0.0);
    Foam::scalarField gsFourS(profile.ldu.nCells(), 0.0);
    Foam::scalarField ih1FourS(profile.ldu.nCells(), 0.0);
    gamg::gaussSeidelSmooth(gsFourP, progression.ldu, progression.source, 4);
    smootherTest::serialGatherSmooth
        (ih1FourP, progression.source, progression.schedules.front(), 4);
    gamg::gaussSeidelSmooth(gsFourS, profile.ldu, profile.naturalSource, 4);
    smootherTest::serialGatherSmooth
        (ih1FourS, profile.naturalSource, profile.originalIh1, 4);
    if (std::memcmp(gsFourP.data(), ih1FourP.data(),
                    gsFourP.size()*sizeof(Foam::scalar)) != 0
     || std::memcmp(gsFourS.data(), ih1FourS.data(),
                    gsFourS.size()*sizeof(Foam::scalar)) != 0
     || std::memcmp(gsFourP.data(), gsFourS.data(),
                    gsFourP.size()*sizeof(Foam::scalar)) != 0)
        throw std::runtime_error("fixture reconciliation four-sweep validation failed");
    std::cout << "FIXTURE_RECONCILIATION_CORRECTNESS"
        << " GSvsIH1_1s=PASS GSvsIH1_4s=PASS fixtureComparison_1s=PASS"
        << " fixtureComparison_4s=PASS\n";

    auto psiGsP = std::make_shared<Foam::scalarField>(progression.ldu.nCells(), 0.0);
    auto psiIh1P = std::make_shared<Foam::scalarField>(progression.ldu.nCells(), 0.0);
    auto psiGsS = std::make_shared<Foam::scalarField>(profile.ldu.nCells(), 0.0);
    auto psiIh1S = std::make_shared<Foam::scalarField>(profile.ldu.nCells(), 0.0);
    if (explicitHugePages)
    {
        adviseAndCollapseHugePages("reconcile.progression.gsPsi", *psiGsP);
        adviseAndCollapseHugePages("reconcile.progression.ih1Psi", *psiIh1P);
        adviseAndCollapseHugePages("reconcile.profile.gsPsi", *psiGsS);
        adviseAndCollapseHugePages("reconcile.profile.ih1Psi", *psiIh1S);
    }
    printReconciliationBuffer("progression", "GS.psi", *psiGsP);
    printReconciliationBuffer("progression", "IH1.psi", *psiIh1P);
    printReconciliationBuffer("profile", "GS.psi", *psiGsS);
    printReconciliationBuffer("profile", "IH1.psi", *psiIh1S);

    const auto gsProgression = [&progression](Foam::scalarField& psi)
    {
        gamg::gaussSeidelSmooth(psi, progression.ldu, progression.source, 1);
    };
    const auto ih1Progression = [&progression](Foam::scalarField& psi)
    {
        smootherTest::serialGatherSmooth
            (psi, progression.source, progression.schedules.front(), 1);
    };
    const auto gsProfile = [&profile](Foam::scalarField& psi)
    {
        gamg::gaussSeidelSmooth(psi, profile.ldu, profile.naturalSource, 1);
    };
    const auto ih1Profile = [&profile](Foam::scalarField& psi)
    {
        smootherTest::serialGatherSmooth
            (psi, profile.naturalSource, profile.originalIh1, 1);
    };

    registerFixtureReconciliationPair("progression", "GS",
        psiGsP, gsProgression);
    registerFixtureReconciliationPair("progression", "OriginalIH1",
        psiIh1P, ih1Progression);
    registerFixtureReconciliationPair("profile", "GS", psiGsS, gsProfile);
    registerFixtureReconciliationPair("profile", "OriginalIH1",
        psiIh1S, ih1Profile);

    if (explicitHugePages)
    {
        adviseAndCollapseHugePages("reconcile.progression.source", progression.source);
        adviseAndCollapseHugePages("reconcile.profile.source", profile.naturalSource);
        prepareProfileHugePages(profile);
    }
    if (!fixtureReconciliationReportPath.empty())
    {
        std::ofstream report(fixtureReconciliationReportPath, std::ios::trunc);
        if (!report) throw std::runtime_error
            ("cannot write fixture reconciliation input report");
        report << "mesh=" << benchmarkMeshName << '\n'
            << "meshPath=" << meshDirectory << '\n'
            << "cells=" << progression.ldu.nCells() << '\n'
            << "faces=" << progression.ldu.nFaces() << '\n'
            << "elementwiseEqual=true\n"
            << "warmupSweeps=4\nmeasuredSweeps=128\n"
            << "mainLoop=GoogleBenchmark State, one smoother call per iteration\n"
            << "roiLoop=steady_clock + ITT markers, 128 one-sweep calls\n";
    }
#ifdef HAVE_ITTNOTIFY
    __itt_pause();
#endif
    benchmark::RunSpecifiedBenchmarks();
    benchmark::Shutdown();
}

void runVtuneSmootherProfile(const SmootherProfileProblem& problem)
{
    if (vtuneSmoother.empty()) return;
#ifndef HAVE_ITTNOTIFY
    static_cast<void>(problem);
    throw std::runtime_error("this build has no VTune ITT support");
#else
    if
    (
        vtuneSweeps < 1
     || vtuneWarmupSweeps < 0
     || (smootherProfileCallMode != "batch"
      && smootherProfileCallMode != "per_sweep")
     || (vtuneSmoother != "gs"
      && vtuneSmoother != "ih1"
      && vtuneSmoother != "ih1w2"
      && vtuneSmoother != "original_ih1")
    ) throw std::runtime_error("invalid VTune smoother profile options");

    __itt_pause();
    const gamg::GAMGMatrix& ldu = problem.ldu;
    const Foam::scalarField& naturalSource = problem.naturalSource;
    const fwgamg::Matrix& ih1 = problem.ih1;
    const Foam::scalarField& ih1Source = problem.ih1Source;
    const bool useOriented = vtuneSmoother == "ih1w2";
    const fwgamg::Matrix& selected = useOriented ? problem.ih1w2 : ih1;
    const Foam::scalarField& selectedSource =
        useOriented ? problem.ih1w2Source : ih1Source;
    const auto execute = [&](Foam::scalarField& psi, const Foam::label sweeps)
    {
        if (vtuneSmoother == "gs")
            gamg::gaussSeidelSmooth(psi, ldu, naturalSource, sweeps);
        else if (vtuneSmoother == "original_ih1")
            smootherTest::serialGatherSmooth
            (
                psi, naturalSource, problem.originalIh1, sweeps
            );
        else
            selected.smooth(psi, selectedSource, sweeps, false);
    };
    Foam::scalarField psi(ldu.nCells(), 0.0);
    if (explicitHugePages)
        adviseAndCollapseHugePages("profile.psi", psi, true);

    if (smootherProfileCallMode == "batch")
        execute(psi, vtuneWarmupSweeps);
    else
        for (Foam::label sweep=0; sweep<vtuneWarmupSweeps; ++sweep)
            execute(psi, 1);
    std::fill(psi.begin(), psi.end(), 0.0);

    const auto begin = std::chrono::steady_clock::now();
    __itt_resume();
    if (smootherProfileCallMode == "batch")
        execute(psi, vtuneSweeps);
    else
        for (Foam::label sweep=0; sweep<vtuneSweeps; ++sweep)
            execute(psi, 1);
    __itt_pause();
    const double seconds = std::chrono::duration<double>
    (
        std::chrono::steady_clock::now() - begin
    ).count();
    double checksum = 0;
    for (const Foam::scalar value : psi) checksum += value;
    std::cout << "VTune smoother ROI"
        << " variant=" << vtuneSmoother
        << " mesh=" << benchmarkMeshName
        << " level=0"
        << " cells=" << ldu.nCells()
        << " faces=" << ldu.nFaces()
        << " nnz=" << ldu.nCells() + 2*ldu.nFaces()
        << " originalIh1PermutationHash="
        << hashLabels(problem.originalIh1.waveCells)
        << " warmupSweeps=" << vtuneWarmupSweeps
        << " sweeps=" << vtuneSweeps
        << " callMode=" << smootherProfileCallMode
        << " smootherInvocations="
        << (smootherProfileCallMode == "batch" ? 1 : vtuneSweeps)
        << " elapsed=" << std::setprecision(17) << seconds
        << " checksum=" << checksum << '\n';
#endif
}

void registerLevelBenchmarks(const Problem& problem)
{
    const std::size_t registeredLevels = ih1w5Experiment
        ? std::size_t(1) : problem.baseline.matrices().size();
    for (std::size_t level=0; level<registeredLevels; ++level)
    {
        const gamg::GAMGMatrix* const ldu = &problem.baseline.matrices()[level];
        const fwgamg::Matrix* const natural = &problem.natural[level];
        const fwgamg::Matrix* const reordered = &problem.reordered.hierarchy()[level];
        const fwgamg::Matrix* const localNatural =
            &problem.localNatural.hierarchy()[level];
        const fwgamg::Matrix* const localIndex =
            &problem.localIndex.hierarchy()[level];
        const Foam::scalarField* const source = &problem.naturalSource[level];
        const Foam::scalarField* const fwSource = &problem.reorderedSource[level];
        const Foam::scalarField* const localNaturalSource =
            &problem.localNaturalSource[level];
        const Foam::scalarField* const localIndexSource =
            &problem.localIndexSource[level];
        const std::string prefix = "GAMGLevel/"
            + (benchmarkMeshName.empty() ? std::string() : benchmarkMeshName + '/')
            + "L" +
            (level < 10 ? std::string("0") : std::string()) +
            std::to_string(level) + '/';
        const auto finish = [ldu](benchmark::State& state)
        {
            addCounters(state, ldu->nCells(), ldu->nFaces());
        };
        const fwgamg::Matrix* const unbounded =
            &problem.unboundedMatrices[level];

        benchmark::RegisterBenchmark
        (
            (prefix + "A_LDU/GS").c_str(),
            [ldu, source, finish, unbounded](benchmark::State& state)
            {
                Foam::scalarField psi(ldu->nCells(), 0.0);
                for (auto unused : state)
                {
                    static_cast<void>(unused);
                    gamg::gaussSeidelSmooth(psi, *ldu, *source, 1);
                    benchmark::DoNotOptimize(psi.data());
                }
                finish(state);
                addDependencyCounters(state, *unbounded, *unbounded);
            }
        )->MinTime(0.05);

        for (const Problem::WidthSweep& variant : problem.widthSweeps)
        {
            const fwgamg::Matrix* const matrix = &variant.matrices[level];
            const Foam::scalarField* const widthSource =
                &variant.sources[level];
            const std::string name = prefix + "IH1W"
                + std::to_string(variant.width) + "/GS";
            benchmark::RegisterBenchmark
            (
                name.c_str(),
                [matrix, widthSource, finish, unbounded]
                (benchmark::State& state)
                {
                    Foam::scalarField psi(matrix->nCells(), 0.0);
                    if (explicitHugePages)
                    {
                        adviseAndCollapseHugePages
                        (
                            "IH1.psi", psi, false
                        );
                    }
                    for (auto unused : state)
                    {
                        static_cast<void>(unused);
                        matrix->smooth(psi, *widthSource, 1, false);
                        benchmark::DoNotOptimize(psi.data());
                    }
                    finish(state);
                    addDependencyCounters(state, *matrix, *unbounded);
                }
            )->MinTime(0.05);
        }
        for (const Problem::WidthSweep& variant : problem.orientedWidthSweeps)
        {
            const fwgamg::Matrix* const oriented = &variant.matrices[level];
            const Foam::scalarField* const orientedSource =
                &variant.sources[level];
            const std::string name = prefix + "IH1W2_"
                + std::to_string(variant.width) + "/GS";
            benchmark::RegisterBenchmark
            (
                name.c_str(),
                [oriented, orientedSource, finish, unbounded]
                (benchmark::State& state)
                {
                    Foam::scalarField psi(oriented->nCells(), 0.0);
                    if (explicitHugePages)
                        adviseAndCollapseHugePages
                        (
                            "IH1W2.psi", psi, false
                        );
                    for (auto unused : state)
                    {
                        static_cast<void>(unused);
                        oriented->smooth(psi, *orientedSource, 1, false);
                        benchmark::DoNotOptimize(psi.data());
                    }
                    finish(state);
                    addDependencyCounters(state, *oriented, *unbounded);
                }
            )->MinTime(0.05);
        }
        for
        (
            const Problem::WidthSweep& variant
          : problem.slidingWindowSweeps
        )
        {
            const fwgamg::Matrix* const sliding = &variant.matrices[level];
            const Foam::scalarField* const slidingSource =
                &variant.sources[level];
            const std::string name = prefix + "IH1W3_W1024_S"
                + std::to_string(variant.width) + "/GS";
            benchmark::RegisterBenchmark
            (
                name.c_str(),
                [sliding, slidingSource, finish, unbounded]
                (benchmark::State& state)
                {
                    Foam::scalarField psi(sliding->nCells(), 0.0);
                    if (explicitHugePages)
                        adviseAndCollapseHugePages("IH1W3.psi", psi, false);
                    for (auto unused : state)
                    {
                        static_cast<void>(unused);
                        sliding->smooth(psi, *slidingSource, 1, false);
                        benchmark::DoNotOptimize(psi.data());
                    }
                    finish(state);
                    addDependencyCounters(state, *sliding, *unbounded);
                }
            )->MinTime(0.05);
        }
        for
        (
            const Problem::AdaptiveGapSweep& variant
          : problem.adaptiveGapSweeps
        )
        {
            const fwgamg::Matrix* const adaptive =
                &variant.matrices[level];
            const Foam::scalarField* const adaptiveSource =
                &variant.sources[level];
            const std::string name = prefix + variant.name + "/GS";
            benchmark::RegisterBenchmark
            (
                name.c_str(),
                [adaptive, adaptiveSource, finish, unbounded]
                (benchmark::State& state)
                {
                    Foam::scalarField psi(adaptive->nCells(), 0.0);
                    if (explicitHugePages)
                        adviseAndCollapseHugePages("IH1W4.psi", psi, false);
                    for (auto unused : state)
                    {
                        static_cast<void>(unused);
                        adaptive->smooth(psi, *adaptiveSource, 1, false);
                        benchmark::DoNotOptimize(psi.data());
                    }
                    finish(state);
                    addDependencyCounters(state, *adaptive, *unbounded);
                }
            )->MinTime(0.05);
        }
        for
        (
            const Problem::ReadyFractionSweep& variant
          : problem.readyFractionSweeps
        )
        {
            const fwgamg::Matrix* const adaptive = &variant.matrix;
            const Foam::scalarField* const adaptiveSource = &variant.source;
            const std::string name = prefix + variant.name + "/GS";
            benchmark::RegisterBenchmark
            (
                name.c_str(),
                [adaptive, adaptiveSource, finish, unbounded]
                (benchmark::State& state)
                {
                    Foam::scalarField psi(adaptive->nCells(), 0.0);
                    if (explicitHugePages)
                        adviseAndCollapseHugePages("IH1W5.psi", psi, false);
                    for (auto unused : state)
                    {
                        static_cast<void>(unused);
                        adaptive->smooth(psi, *adaptiveSource, 1, false);
                        benchmark::DoNotOptimize(psi.data());
                    }
                    finish(state);
                    addDependencyCounters(state, *adaptive, *unbounded);
                }
            )->MinTime(0.05);
        }
        benchmark::RegisterBenchmark
        (
            (prefix + "IH1U/GS").c_str(),
            [unbounded, &problem, level, finish](benchmark::State& state)
            {
                const Foam::scalarField& source =
                    problem.unboundedSources[level];
                Foam::scalarField psi(unbounded->nCells(), 0.0);
                if (explicitHugePages)
                    adviseAndCollapseHugePages("IH1U.psi", psi, false);
                for (auto unused : state)
                {
                    static_cast<void>(unused);
                    unbounded->smooth(psi, source, 1, false);
                    benchmark::DoNotOptimize(psi.data());
                }
                finish(state);
                addDependencyCounters(state, *unbounded, *unbounded);
            }
        )->MinTime(0.05);
        const fwgamg::Matrix* const sliced =
            &problem.slicedMatrices[level];
        benchmark::RegisterBenchmark
        (
            (prefix + "IH1S1024/GS").c_str(),
            [sliced, &problem, level, finish, unbounded]
            (benchmark::State& state)
            {
                const Foam::scalarField& source =
                    problem.slicedSources[level];
                Foam::scalarField psi(sliced->nCells(), 0.0);
                if (explicitHugePages)
                    adviseAndCollapseHugePages("IH1S1024.psi", psi, false);
                for (auto unused : state)
                {
                    static_cast<void>(unused);
                    sliced->smooth(psi, source, 1, false);
                    benchmark::DoNotOptimize(psi.data());
                }
                finish(state);
                addDependencyCounters(state, *sliced, *unbounded);
            }
        )->MinTime(0.05);
        const fwgamg::Matrix* const continuing =
            &problem.continuingMatrices[level];
        benchmark::RegisterBenchmark
        (
            (prefix + "IH1C1024/GS").c_str(),
            [continuing, &problem, level, finish, unbounded]
            (benchmark::State& state)
            {
                const Foam::scalarField& source =
                    problem.continuingSources[level];
                Foam::scalarField psi(continuing->nCells(), 0.0);
                if (explicitHugePages)
                    adviseAndCollapseHugePages("IH1C1024.psi", psi, false);
                for (auto unused : state)
                {
                    static_cast<void>(unused);
                    continuing->smooth(psi, source, 1, false);
                    benchmark::DoNotOptimize(psi.data());
                }
                finish(state);
                addDependencyCounters(state, *continuing, *unbounded);
            }
        )->MinTime(0.05);
        const fwgamg::Matrix* const frontierContinuing =
            &problem.frontierContinuingMatrices[level];
        benchmark::RegisterBenchmark
        (
            (prefix + "IH1C2_1024/GS").c_str(),
            [frontierContinuing, &problem, level, finish, unbounded]
            (benchmark::State& state)
            {
                const Foam::scalarField& source =
                    problem.frontierContinuingSources[level];
                Foam::scalarField psi(frontierContinuing->nCells(), 0.0);
                if (explicitHugePages)
                {
                    adviseAndCollapseHugePages
                    (
                        "IH1C2_1024.psi", psi, false
                    );
                }
                for (auto unused : state)
                {
                    static_cast<void>(unused);
                    frontierContinuing->smooth(psi, source, 1, false);
                    benchmark::DoNotOptimize(psi.data());
                }
                finish(state);
                addDependencyCounters
                (
                    state, *frontierContinuing, *unbounded
                );
            }
        )->MinTime(0.05);
        benchmark::RegisterBenchmark
        (
            (prefix + "B_CSRNatural/GS").c_str(),
            [natural, source, finish](benchmark::State& state)
            {
                Foam::scalarField psi(natural->nCells(), 0.0);
                for (auto unused : state)
                {
                    static_cast<void>(unused);
                    natural->smooth(psi, *source, 1, false);
                    benchmark::DoNotOptimize(psi.data());
                }
                finish(state);
            }
        )->MinTime(0.05);
        benchmark::RegisterBenchmark
        (
            (prefix + "C_CSRIndexKahn/GS").c_str(),
            [reordered, fwSource, finish](benchmark::State& state)
            {
                Foam::scalarField psi(reordered->nCells(), 0.0);
                for (auto unused : state)
                {
                    static_cast<void>(unused);
                    reordered->smooth(psi, *fwSource, 1, false);
                    benchmark::DoNotOptimize(psi.data());
                }
                finish(state);
            }
        )->MinTime(0.05);

        const auto registerSpmv = [&](const std::string& variant, auto operation)
        {
            benchmark::RegisterBenchmark
            (
                (prefix + variant + "/SpMV").c_str(), operation
            )->MinTime((amdProfileRoi || amdPcmSignalRoi) ? 10.0 : 0.05);
        };
        registerSpmv
        (
            "A_LDU",
            [ldu, source, finish](benchmark::State& state)
            {
                Foam::scalarField result(ldu->nCells(), 0.0);
                if (explicitHugePages)
                    adviseAndCollapseHugePages
                    (
                        "LDU.result", result, false
                    );
                for (auto unused : state)
                {
                    static_cast<void>(unused);
                    gamg::multiply(result, *ldu, *source);
                    benchmark::DoNotOptimize(result.data());
                }
                finish(state);
            }
        );

        if (level == 0)
        {
            const auto registerColourSweep =
            [finish]
            (
                const std::string& variant,
                const fwgamg::Matrix* const matrix,
                const Foam::scalarField* const input
            )
            {
                benchmark::RegisterBenchmark
                (
                    ("GAMGColour/L00/" + variant).c_str(),
                    [matrix, input, finish](benchmark::State& state)
                    {
                        PageAlignedScalars field(matrix->nCells());
                        PageAlignedScalars result(matrix->nCells() + 512);
                        std::copy(input->begin(), input->end(), field.data);
                        Foam::scalar* const colouredResult =
                            result.data + 8*state.range(0);
                        for (auto unused : state)
                        {
                            static_cast<void>(unused);
                            matrix->multiplyLduOrderDirectFlatEdgeWiseRaw
                            (
                                colouredResult, field.data
                            );
                            benchmark::DoNotOptimize(colouredResult);
                        }
                        state.counters["resultOffsetBytes"] =
                            64*state.range(0);
                        finish(state);
                    }
                )->DenseRange(0, 63)->MinTime(0.02);
            };
            registerColourSweep("Natural", natural, source);
            registerColourSweep("IndexKahn", reordered, fwSource);
        }
        registerSpmv
        (
            "A2_LDUOwnerAccumulated",
            [ldu, source, finish](benchmark::State& state)
            {
                Foam::scalarField result;
                for (auto unused : state)
                {
                    static_cast<void>(unused);
                    gamg::multiplyOwnerAccumulated(result, *ldu, *source);
                    benchmark::DoNotOptimize(result.data());
                }
                finish(state);
            }
        );
        registerSpmv
        (
            "B_CSRNatural",
            [natural, source, finish](benchmark::State& state)
            {
                Foam::scalarField result;
                for (auto unused : state)
                {
                    static_cast<void>(unused);
                    natural->multiply(result, *source);
                    benchmark::DoNotOptimize(result.data());
                }
                finish(state);
            }
        );
        registerSpmv
        (
            "B2_CSRFlatEdgeNatural",
            [natural, source, finish](benchmark::State& state)
            {
                Foam::scalarField result;
                for (auto unused : state)
                {
                    static_cast<void>(unused);
                    natural->multiplyFlatEdgeWise(result, *source);
                    benchmark::DoNotOptimize(result.data());
                }
                finish(state);
            }
        );
        registerSpmv
        (
            "B3_CSRDirectFlatEdgeNatural",
            [natural, source, finish](benchmark::State& state)
            {
                Foam::scalarField result(natural->nCells(), 0.0);
                if (explicitHugePages)
                    adviseAndCollapseHugePages
                    (
                        "fw.directResult", result, false
                    );
                for (auto unused : state)
                {
                    static_cast<void>(unused);
                    natural->multiplyDirectFlatEdgeWise(result, *source);
                    benchmark::DoNotOptimize(result.data());
                }
                finish(state);
            }
        );
        registerSpmv
        (
            "B3A_CSRDirectFlatOwnerAccumulatedNatural",
            [natural, source, finish](benchmark::State& state)
            {
                Foam::scalarField result;
                for (auto unused : state)
                {
                    static_cast<void>(unused);
                    natural->multiplyDirectFlatOwnerAccumulated
                    (
                        result, *source
                    );
                    benchmark::DoNotOptimize(result.data());
                }
                finish(state);
            }
        );
        registerSpmv
        (
            "B3B_CSRDirectFlatOwnerRunAccumulatedNatural",
            [natural, source, finish](benchmark::State& state)
            {
                Foam::scalarField result;
                for (auto unused : state)
                {
                    static_cast<void>(unused);
                    natural->multiplyDirectFlatOwnerRunAccumulated
                    (
                        result, *source
                    );
                    benchmark::DoNotOptimize(result.data());
                }
                finish(state);
            }
        );
        registerSpmv
        (
            "B4_LDUOrderDirectFlatEdgeNatural",
            [natural, source, finish](benchmark::State& state)
            {
                Foam::scalarField result(natural->nCells(), 0.0);
                if (explicitHugePages)
                    adviseAndCollapseHugePages
                    (
                        "fw.lduOrderResult", result, false
                    );
                for (auto unused : state)
                {
                    static_cast<void>(unused);
                    natural->multiplyLduOrderDirectFlatEdgeWise
                    (
                        result, *source
                    );
                    benchmark::DoNotOptimize(result.data());
                }
                finish(state);
            }
        );
        registerSpmv
        (
            "C_CSRIndexKahn",
            [reordered, fwSource, finish](benchmark::State& state)
            {
                Foam::scalarField result;
                for (auto unused : state)
                {
                    static_cast<void>(unused);
                    reordered->multiply(result, *fwSource);
                    benchmark::DoNotOptimize(result.data());
                }
                finish(state);
            }
        );
        registerSpmv
        (
            "C2_LDUOrderDirectFlatIndexKahn",
            [reordered, fwSource, finish](benchmark::State& state)
            {
                Foam::scalarField result(reordered->nCells(), 0.0);
                if (explicitHugePages)
                    adviseAndCollapseHugePages
                    (
                        "fw.result", result, false
                    );
                beginAmdProfileRoi();
                for (auto unused : state)
                {
                    static_cast<void>(unused);
                    reordered->multiplyLduOrderDirectFlatEdgeWise
                    (
                        result, *fwSource
                    );
                    benchmark::DoNotOptimize(result.data());
                }
                endAmdProfileRoi();
                finish(state);
            }
        );
        const std::array<std::pair<fwgamg::DirectFlatPrefetch, const char*>, 3>
            prefetchModes{{
                {fwgamg::DirectFlatPrefetch::Field, "Field"},
                {fwgamg::DirectFlatPrefetch::Result, "Result"},
                {fwgamg::DirectFlatPrefetch::FieldAndResult, "Both"}
            }};
        for (const auto& [mode, modeName] : prefetchModes)
        {
            for (const Foam::label distance : {64, 128, 256, 512})
            {
                registerSpmv
                (
                    "C2P_L2_" + std::string(modeName) + "_D"
                  + std::to_string(distance),
                    [reordered, fwSource, finish, mode, distance]
                    (benchmark::State& state)
                    {
                        Foam::scalarField result(reordered->nCells(), 0.0);
                        if (explicitHugePages)
                            adviseAndCollapseHugePages
                            (
                                "fw.prefetchResult", result, false
                            );
                        beginAmdProfileRoi();
                        for (auto unused : state)
                        {
                            static_cast<void>(unused);
                            reordered->multiplyLduOrderDirectFlatEdgeWisePrefetch
                            (
                                result, *fwSource, mode, distance
                            );
                            benchmark::DoNotOptimize(result.data());
                        }
                        endAmdProfileRoi();
                        finish(state);
                    }
                );
            }
        }
        registerSpmv
        (
            "C3_CSRDirectFlatIndexKahn",
            [reordered, fwSource, finish](benchmark::State& state)
            {
                Foam::scalarField result;
                for (auto unused : state)
                {
                    static_cast<void>(unused);
                    reordered->multiplyDirectFlatEdgeWise(result, *fwSource);
                    benchmark::DoNotOptimize(result.data());
                }
                finish(state);
            }
        );

        const auto registerResidual = [&](const std::string& variant, auto operation)
        {
            benchmark::RegisterBenchmark
            (
                (prefix + variant + "/Residual").c_str(), operation
            )->MinTime(0.05);
        };
        registerResidual
        (
            "A_LDU",
            [ldu, source, finish](benchmark::State& state)
            {
                Foam::scalarField result;
                for (auto unused : state)
                {
                    static_cast<void>(unused);
                    gamg::residual(result, *ldu, *source, *source);
                    benchmark::DoNotOptimize(result.data());
                }
                finish(state);
            }
        );
        registerResidual
        (
            "B_CSRNatural",
            [natural, source, finish](benchmark::State& state)
            {
                Foam::scalarField result;
                for (auto unused : state)
                {
                    static_cast<void>(unused);
                    natural->residual(result, *source, *source);
                    benchmark::DoNotOptimize(result.data());
                }
                finish(state);
            }
        );
        registerResidual
        (
            "C_CSRIndexKahn",
            [reordered, fwSource, finish](benchmark::State& state)
            {
                Foam::scalarField result;
                for (auto unused : state)
                {
                    static_cast<void>(unused);
                    reordered->residual(result, *fwSource, *fwSource);
                    benchmark::DoNotOptimize(result.data());
                }
                finish(state);
            }
        );

        const auto registerScale = [&](const std::string& variant, auto operation)
        {
            benchmark::RegisterBenchmark
            (
                (prefix + variant + "/ScaleCorrection").c_str(), operation
            )->MinTime(0.05);
        };
        registerScale
        (
            "A_LDU",
            [ldu, source, finish](benchmark::State& state)
            {
                Foam::scalarField field(*source), work;
                for (auto unused : state)
                {
                    static_cast<void>(unused);
                    gamg::scaleCorrection(field, *ldu, *source, work);
                    benchmark::DoNotOptimize(field.data());
                }
                finish(state);
            }
        );
        registerScale
        (
            "B_CSRNatural",
            [natural, source, finish](benchmark::State& state)
            {
                Foam::scalarField field(*source), work;
                for (auto unused : state)
                {
                    static_cast<void>(unused);
                    natural->scaleCorrection(field, *source, work);
                    benchmark::DoNotOptimize(field.data());
                }
                finish(state);
            }
        );
        registerScale
        (
            "C_CSRIndexKahn",
            [reordered, fwSource, finish](benchmark::State& state)
            {
                Foam::scalarField field(*fwSource), work;
                for (auto unused : state)
                {
                    static_cast<void>(unused);
                    reordered->scaleCorrection(field, *fwSource, work);
                    benchmark::DoNotOptimize(field.data());
                }
                finish(state);
            }
        );

        const auto registerPackedVariant =
        [prefix, finish]
        (
            const std::string& name,
            const fwgamg::Matrix* const matrix,
            const Foam::scalarField* const variantSource
        )
        {
            benchmark::RegisterBenchmark
            (
                (prefix + name + "/GS").c_str(),
                [matrix, variantSource, finish](benchmark::State& state)
                {
                    Foam::scalarField psi(matrix->nCells(), 0.0);
                    for (auto unused : state)
                    {
                        static_cast<void>(unused);
                        matrix->smooth(psi, *variantSource, 1, false);
                        benchmark::DoNotOptimize(psi.data());
                    }
                    finish(state);
                }
            )->MinTime(0.05);
            benchmark::RegisterBenchmark
            (
                (prefix + name + "/SpMV").c_str(),
                [matrix, variantSource, finish](benchmark::State& state)
                {
                    Foam::scalarField result;
                    for (auto unused : state)
                    {
                        static_cast<void>(unused);
                        matrix->multiply(result, *variantSource);
                        benchmark::DoNotOptimize(result.data());
                    }
                    finish(state);
                }
            )->MinTime(0.05);
            benchmark::RegisterBenchmark
            (
                (prefix + name + "/Residual").c_str(),
                [matrix, variantSource, finish](benchmark::State& state)
                {
                    Foam::scalarField result;
                    for (auto unused : state)
                    {
                        static_cast<void>(unused);
                        matrix->residual
                        (
                            result, *variantSource, *variantSource
                        );
                        benchmark::DoNotOptimize(result.data());
                    }
                    finish(state);
                }
            )->MinTime(0.05);
            benchmark::RegisterBenchmark
            (
                (prefix + name + "/ScaleCorrection").c_str(),
                [matrix, variantSource, finish](benchmark::State& state)
                {
                    Foam::scalarField field(*variantSource), work;
                    for (auto unused : state)
                    {
                        static_cast<void>(unused);
                        matrix->scaleCorrection
                        (
                            field, *variantSource, work
                        );
                        benchmark::DoNotOptimize(field.data());
                    }
                    finish(state);
                }
            )->MinTime(0.05);
        };
        registerPackedVariant
        (
            "D_CSRLocalNatural", localNatural, localNaturalSource
        );
        registerPackedVariant
        (
            "E_CSRLocalIndexKahn", localIndex, localIndexSource
        );
    }
}

void printLocality(const Problem& problem)
{
    std::cout << "GAMG coarse-level locality diagnostics\n"
        << "level variant cells nnz avgDegree colMedian colP90 colP99 "
           "successiveMedian successiveP90 successiveP99 same64B% same4KiB% "
           "dependencyLevels meanWidth maxWidth\n";
    for (std::size_t level=0; level<problem.natural.size(); ++level)
    {
        const gamg::GAMGMatrix& ldu = problem.baseline.matrices()[level];
        const std::vector<std::size_t> naturalWidths = naturalDependencyWidths(ldu);
        const fwgamg::Matrix& localNatural =
            problem.localNatural.hierarchy()[level];
        const fwgamg::Matrix& localIndex =
            problem.localIndex.hierarchy()[level];
        const std::vector<std::size_t> localNaturalWidths =
            naturalDependencyWidths(localNatural);
        std::vector<std::size_t> localIndexWidths;
        const auto& starts = localIndex.levelStarts();
        for (std::size_t i=0; i + 1<starts.size(); ++i)
            localIndexWidths.push_back(starts[i + 1] - starts[i]);
        for (const auto& entry : std::vector<std::pair<const char*, Locality>>
        {
            {"B", locality(problem.natural[level], naturalWidths)},
            {"D", locality(localNatural, localNaturalWidths)},
            {"E", locality(localIndex, localIndexWidths)}
        })
        {
            const Locality& value = entry.second;
            std::cout << level << ' ' << entry.first << ' '
                << ldu.nCells() << ' ' << ldu.nCells() + 2*ldu.nFaces() << ' '
                << 2.0*ldu.nFaces()/ldu.nCells() << ' '
                << value.colMedian << ' ' << value.colP90 << ' '
                << value.colP99 << ' ' << value.successiveMedian << ' '
                << value.successiveP90 << ' ' << value.successiveP99 << ' '
                << value.sameCacheLine << ' ' << value.samePage << ' '
                << value.dependencyLevels << ' ' << value.meanWidth << ' '
                << value.maxWidth << '\n';
        }
    }
    std::cout << std::flush;
}

void printIh1w5Diagnostics(const Problem& problem)
{
    if (!ih1w5Experiment) return;

    const Problem::WidthSweep* bounded1024 = nullptr;
    for (const Problem::WidthSweep& variant : problem.widthSweeps)
        if (variant.width == 1024) bounded1024 = &variant;
    if (!bounded1024 || bounded1024->matrices.empty())
        throw std::runtime_error("IH1W5 diagnostics require IH1W1024");

    const OrderingDiagnosticStats preliminary = orderingDiagnosticStats
    (
        bounded1024->matrices.front(), nullptr,
        std::numeric_limits<double>::infinity()
    );
    const double largeJumpThreshold = preliminary.rowJumpP99;
    std::cout << "IH1W5 ordering diagnostics"
        << " baselineLargeJumpThreshold=" << largeJumpThreshold << '\n';
    std::cout << "variant orderingMs setupMs chunks chunkMin chunkP10 "
        << "chunkP50 chunkP90 chunkMean chunkMax targetP10 targetP50 "
        << "targetP90 readyP10 readyP50 readyP90 rowJumpTotal rowP90 "
        << "rowP99 largeJumps deterministic\n";

    const auto print = [largeJumpThreshold]
    (
        const std::string& name,
        const fwgamg::Matrix& matrix,
        const fwgamg::LevelSetupTiming& setup,
        const std::vector<smootherTest::AdaptiveReadyChunkDiagnostic>* diagnostics,
        const bool deterministic
    )
    {
        const OrderingDiagnosticStats stats = orderingDiagnosticStats
        (
            matrix, diagnostics, largeJumpThreshold
        );
        std::cout << name << ' ' << 1e3*setup.scheduleSeconds << ' '
            << setupTotalMilliseconds(setup) << ' ' << stats.chunks << ' '
            << stats.chunkMin << ' ' << stats.chunkP10 << ' '
            << stats.chunkP50 << ' ' << stats.chunkP90 << ' '
            << stats.chunkMean << ' ' << stats.chunkMax << ' '
            << stats.targetP10 << ' ' << stats.targetP50 << ' '
            << stats.targetP90 << ' ' << stats.readyP10 << ' '
            << stats.readyP50 << ' ' << stats.readyP90 << ' '
            << stats.rowJumpTotal << ' ' << stats.rowJumpP90 << ' '
            << stats.rowJumpP99 << ' ' << stats.largeJumps << ' '
            << (deterministic ? "PASS" : "N/A") << '\n';
    };

    print
    (
        "IH1W1024", bounded1024->matrices.front(),
        bounded1024->setup.front(), nullptr, true
    );
    for (const Problem::AdaptiveGapSweep& variant : problem.adaptiveGapSweeps)
    {
        print
        (
            variant.name, variant.matrices.front(), variant.setup.front(),
            nullptr, true
        );
    }
    for (const Problem::ReadyFractionSweep& variant : problem.readyFractionSweeps)
    {
        print
        (
            variant.name, variant.matrix, variant.setup,
            &variant.diagnostics, variant.deterministic
        );
        if (ih1w5TraceDirectory.empty()) for
        (
            std::size_t chunk=0;
            chunk<variant.diagnostics.size();
            ++chunk
        )
        {
            const auto& diagnostic = variant.diagnostics[chunk];
            std::cout << "IH1W5 chunk variant=" << variant.name
                << " index=" << chunk
                << " readySize=" << diagnostic.readySize
                << " targetWidth=" << diagnostic.targetWidth
                << " searchMinWidth=" << diagnostic.searchMinWidth
                << " searchMaxWidth=" << diagnostic.searchMaxWidth
                << " chosenChunkSize=" << diagnostic.chosenChunkSize
                << " largestGap=" << diagnostic.largestGap << '\n';
        }
    }
    std::cout << std::flush;
}

void writeIh1w5ChunkTraces(const Problem& problem)
{
    if (!ih1w5Experiment || ih1w5TraceDirectory.empty()) return;
    const std::filesystem::path directory(ih1w5TraceDirectory);
    std::filesystem::create_directories(directory);
    const std::string meshName = safeFileName
    (
        benchmarkMeshName.empty() ? "mesh" : benchmarkMeshName
    );
    for (const Problem::ReadyFractionSweep& variant : problem.readyFractionSweeps)
    {
        const std::filesystem::path path = directory/
        (
            meshName + '_' + safeFileName(variant.name) + "_chunks.csv"
        );
        std::ofstream output(path);
        if (!output)
            throw std::runtime_error("cannot open IH1W5 chunk trace: " + path.string());
        output << "chunkIndex,readySize,targetWidth,searchMinWidth,"
            << "searchMaxWidth,chosenChunkSize,largestGap\n";
        for (std::size_t chunk=0; chunk<variant.diagnostics.size(); ++chunk)
        {
            const auto& diagnostic = variant.diagnostics[chunk];
            output << chunk << ',' << diagnostic.readySize << ','
                << diagnostic.targetWidth << ','
                << diagnostic.searchMinWidth << ','
                << diagnostic.searchMaxWidth << ','
                << diagnostic.chosenChunkSize << ','
                << diagnostic.largestGap << '\n';
        }
        if (!output)
            throw std::runtime_error("failed writing IH1W5 chunk trace: " + path.string());
        std::cout << "IH1W5 chunk trace variant=" << variant.name
            << " path=\"" << path.string() << "\" rows="
            << variant.diagnostics.size() << '\n';
    }
}

void printFlatEdgeSetup(const Problem& problem)
{
    double indirectSeconds = 0;
    double directSeconds = 0;
    std::size_t indirectBytes = 0;
    std::size_t directBytes = 0;
    std::cout << "GAMG flat-edge metadata diagnostics\n"
        << "level faces indirectMs directMs indirectBytes directBytes\n";
    for (std::size_t level=0; level<problem.natural.size(); ++level)
    {
        const auto& matrix = problem.natural[level];
        const auto& timing = problem.naturalSetup[level];
        const std::size_t levelIndirectBytes =
            matrix.edgeOwners().size()*sizeof(Foam::label)
          + matrix.upperEntries().size()*sizeof(Foam::label);
        const std::size_t levelDirectBytes =
            matrix.directEdgeOwners().size()*sizeof(Foam::label)
          + matrix.directEdgeColumns().size()*sizeof(Foam::label)
          + matrix.directEdgeCoeffs().size()*sizeof(Foam::scalar);
        indirectSeconds += timing.flatEdgeMetadataSeconds;
        directSeconds += timing.directFlatEdgeMetadataSeconds;
        indirectBytes += levelIndirectBytes;
        directBytes += levelDirectBytes;
        std::cout << level << ' ' << matrix.nFaces() << ' '
            << 1e3*timing.flatEdgeMetadataSeconds << ' '
            << 1e3*timing.directFlatEdgeMetadataSeconds << ' '
            << levelIndirectBytes << ' ' << levelDirectBytes << '\n';
    }
    std::cout << "total " << indirectBytes/sizeof(Foam::label)/2 << ' '
        << 1e3*indirectSeconds << ' ' << 1e3*directSeconds << ' '
        << indirectBytes << ' ' << directBytes << '\n' << std::flush;
}

double maximumDifference
(
    const Foam::scalarField& left,
    const Foam::scalarField& right
)
{
    if (left.size() != right.size())
        throw std::runtime_error("SpMV validation field size mismatch");
    double result = 0;
    for (std::size_t i=0; i<left.size(); ++i)
        result = std::max(result, std::abs(left[i] - right[i]));
    return result;
}

void validateSpmv(const Problem& problem)
{
    double rowDifference = 0;
    double flatDifference = 0;
    double directDifference = 0;
    double lduOrderDirectDifference = 0;
    double reorderedLduOrderDirectDifference = 0;
    double reorderedDirectDifference = 0;
    double rawLduOrderDirectDifference = 0;
    bool directExact = true;
    bool lduOrderDirectExact = true;
    bool reorderedLduOrderDirectExact = true;
    double prefetchDifference = 0;
    double lduOwnerAccumulatedDifference = 0;
    double directOwnerAccumulatedDifference = 0;
    double directOwnerRunAccumulatedDifference = 0;
    std::size_t directOwnerOrderMismatches = 0;
    std::size_t directColumnOrderMismatches = 0;
    std::size_t directCoefficientOrderMismatches = 0;
    std::vector<bool> widthSweepExact(problem.widthSweeps.size(), true);
    bool unboundedSweepExact = true;
    bool slicedSweepExact = true;
    bool continuingSweepExact = true;
    bool frontierContinuingSweepExact = true;
    bool orientedSweepExact = true;
    bool slidingWindowSweepExact = true;
    std::vector<bool> adaptiveGapSweepExact
    (
        problem.adaptiveGapSweeps.size(), true
    );
    std::vector<bool> readyFractionSweepExact
    (
        problem.readyFractionSweeps.size(), true
    );
    bool readyFractionDeterministic = true;
    bool orientedChunkMembershipExact = true;
    std::size_t orientedChunks = 0;
    std::size_t orientedReversedChunks = 0;
    bool slicedPermutationExact = true;
    bool slicedLevelStartsValid = true;
    bool frontierContinuingNarrowExact = true;
    std::size_t frontierContinuingNarrowLevels = 0;
    std::size_t boundedPermutationMismatches = 0;
    std::size_t continuingPermutationMismatches = 0;
    std::size_t frontierContinuingPermutationMismatches = 0;
    for (std::size_t level=0; level<problem.natural.size(); ++level)
    {
        Foam::scalarField referencePsi
        (
            problem.baseline.matrices()[level].nCells(), 0.0
        );
        gamg::gaussSeidelSmooth
        (
            referencePsi,
            problem.baseline.matrices()[level],
            problem.naturalSource[level],
            1
        );
        for
        (
            std::size_t variantIndex=0;
            variantIndex<problem.widthSweeps.size();
            ++variantIndex
        )
        {
            const Problem::WidthSweep& variant =
                problem.widthSweeps[variantIndex];
            const fwgamg::Matrix& matrix = variant.matrices[level];
            Foam::scalarField actualPsi(matrix.nCells(), 0.0);
            matrix.smooth(actualPsi, variant.sources[level], 1, false);
            Foam::scalarField naturalPsi(matrix.nCells());
            for (Foam::label row=0; row<matrix.nCells(); ++row)
                naturalPsi[matrix.newToOld()[row]] = actualPsi[row];
            widthSweepExact[variantIndex] =
                widthSweepExact[variantIndex]
             && naturalPsi == referencePsi;
        }
        const fwgamg::Matrix& unbounded = problem.unboundedMatrices[level];
        Foam::scalarField unboundedPsi(unbounded.nCells(), 0.0);
        unbounded.smooth
        (
            unboundedPsi, problem.unboundedSources[level], 1, false
        );
        Foam::scalarField naturalUnboundedPsi(unbounded.nCells());
        for (Foam::label row=0; row<unbounded.nCells(); ++row)
        {
            naturalUnboundedPsi[unbounded.newToOld()[row]] =
                unboundedPsi[row];
        }
        unboundedSweepExact =
            unboundedSweepExact && naturalUnboundedPsi == referencePsi;

        const fwgamg::Matrix& sliced = problem.slicedMatrices[level];
        Foam::scalarField slicedPsi(sliced.nCells(), 0.0);
        sliced.smooth(slicedPsi, problem.slicedSources[level], 1, false);
        Foam::scalarField naturalSlicedPsi(sliced.nCells());
        for (Foam::label row=0; row<sliced.nCells(); ++row)
            naturalSlicedPsi[sliced.newToOld()[row]] = slicedPsi[row];
        slicedSweepExact =
            slicedSweepExact && naturalSlicedPsi == referencePsi;

        const bool permutationExact =
            sliced.newToOld() == unbounded.newToOld();
        slicedPermutationExact = slicedPermutationExact && permutationExact;
        std::vector<Foam::label> expectedSlicedStarts{0};
        for
        (
            std::size_t naturalLevel=0;
            naturalLevel + 1<unbounded.levelStarts().size();
            ++naturalLevel
        )
        {
            const Foam::label begin =
                unbounded.levelStarts()[naturalLevel];
            const Foam::label end =
                unbounded.levelStarts()[naturalLevel + 1];
            for (Foam::label split=begin + 1024; split<end; split += 1024)
                expectedSlicedStarts.push_back(split);
            expectedSlicedStarts.push_back(end);
        }
        const bool levelStartsValid =
            sliced.levelStarts() == expectedSlicedStarts;
        slicedLevelStartsValid =
            slicedLevelStartsValid && levelStartsValid;

        const Problem::WidthSweep* bounded1024 = nullptr;
        for (const Problem::WidthSweep& variant : problem.widthSweeps)
            if (variant.width == 1024) bounded1024 = &variant;
        if (!bounded1024)
            throw std::runtime_error("IH1W1024 validation matrix is missing");
        const std::vector<Foam::label>& boundedPermutation =
            bounded1024->matrices[level].newToOld();
        std::size_t levelMismatches = 0;
        for (std::size_t row=0; row<boundedPermutation.size(); ++row)
            levelMismatches +=
                boundedPermutation[row] != unbounded.newToOld()[row];
        boundedPermutationMismatches += levelMismatches;

        for
        (
            const Problem::WidthSweep& orientedVariant
          : problem.orientedWidthSweeps
        )
        {
            const Problem::WidthSweep* boundedVariant = nullptr;
            for (const Problem::WidthSweep& variant : problem.widthSweeps)
                if (variant.width == orientedVariant.width)
                    boundedVariant = &variant;
            if (!boundedVariant)
                throw std::runtime_error
                (
                    "matching IH1W validation matrix is missing"
                );
            const fwgamg::Matrix& oriented =
                orientedVariant.matrices[level];
            Foam::scalarField orientedPsi(oriented.nCells(), 0.0);
            oriented.smooth
            (
                orientedPsi, orientedVariant.sources[level], 1, false
            );
            Foam::scalarField naturalOrientedPsi(oriented.nCells());
            for (Foam::label row=0; row<oriented.nCells(); ++row)
                naturalOrientedPsi[oriented.newToOld()[row]] =
                    orientedPsi[row];
            const bool levelExact = naturalOrientedPsi == referencePsi;
            orientedSweepExact = orientedSweepExact && levelExact;
            const OrientedChunkStats stats = orientedChunkStats
            (
                boundedVariant->matrices[level], oriented
            );
            orientedChunkMembershipExact =
                orientedChunkMembershipExact && stats.valid;
            orientedChunks += stats.total;
            orientedReversedChunks += stats.reversed;
            std::cout << "GAMG IH1W2 permutation L" << level
                << " width=" << orientedVariant.width
                << " exact=" << (levelExact ? "PASS" : "FAIL")
                << " chunkMembership="
                << (stats.valid ? "PASS" : "FAIL")
                << " reversedChunks=" << stats.reversed
                << '/' << stats.total << '\n';
        }

        for
        (
            const Problem::WidthSweep& slidingVariant
          : problem.slidingWindowSweeps
        )
        {
            const fwgamg::Matrix& sliding =
                slidingVariant.matrices[level];
            Foam::scalarField slidingPsi(sliding.nCells(), 0.0);
            sliding.smooth
            (
                slidingPsi, slidingVariant.sources[level], 1, false
            );
            Foam::scalarField naturalSlidingPsi(sliding.nCells());
            for (Foam::label row=0; row<sliding.nCells(); ++row)
                naturalSlidingPsi[sliding.newToOld()[row]] = slidingPsi[row];
            const bool levelExact = naturalSlidingPsi == referencePsi;
            slidingWindowSweepExact =
                slidingWindowSweepExact && levelExact;
            std::cout << "GAMG IH1W3 permutation L" << level
                << " W=1024 S=" << slidingVariant.width
                << " exact=" << (levelExact ? "PASS" : "FAIL")
                << " executionLevels="
                << sliding.levelStarts().size() - 1 << '\n';
        }

        for
        (
            std::size_t variantIndex=0;
            variantIndex<problem.adaptiveGapSweeps.size();
            ++variantIndex
        )
        {
            const Problem::AdaptiveGapSweep& variant =
                problem.adaptiveGapSweeps[variantIndex];
            if (level >= variant.matrices.size()) continue;
            const fwgamg::Matrix& adaptive = variant.matrices[level];
            Foam::scalarField adaptivePsi(adaptive.nCells(), 0.0);
            adaptive.smooth
            (
                adaptivePsi, variant.sources[level], 1, false
            );
            Foam::scalarField naturalAdaptivePsi(adaptive.nCells());
            for (Foam::label row=0; row<adaptive.nCells(); ++row)
                naturalAdaptivePsi[adaptive.newToOld()[row]] =
                    adaptivePsi[row];
            const bool levelExact = naturalAdaptivePsi == referencePsi;
            adaptiveGapSweepExact[variantIndex] =
                adaptiveGapSweepExact[variantIndex] && levelExact;
            std::cout << "GAMG IH1W4 permutation L" << level
                << " variant=" << variant.name
                << " min=" << variant.minWidth
                << " target=" << variant.targetWidth
                << " max=" << variant.maxWidth
                << " exact=" << (levelExact ? "PASS" : "FAIL")
                << " chunks=" << adaptive.levelStarts().size() - 1
                << '\n';
        }

        if (level == 0)
        {
            for
            (
                std::size_t variantIndex=0;
                variantIndex<problem.readyFractionSweeps.size();
                ++variantIndex
            )
            {
                const Problem::ReadyFractionSweep& variant =
                    problem.readyFractionSweeps[variantIndex];
                Foam::scalarField adaptivePsi(variant.matrix.nCells(), 0.0);
                variant.matrix.smooth
                (
                    adaptivePsi, variant.source, 1, false
                );
                Foam::scalarField naturalAdaptivePsi
                (
                    variant.matrix.nCells()
                );
                for
                (
                    Foam::label row=0;
                    row<variant.matrix.nCells();
                    ++row
                )
                {
                    naturalAdaptivePsi[variant.matrix.newToOld()[row]] =
                        adaptivePsi[row];
                }
                const bool exact = naturalAdaptivePsi == referencePsi;
                readyFractionSweepExact[variantIndex] = exact;
                readyFractionDeterministic =
                    readyFractionDeterministic && variant.deterministic;
                std::cout << "GAMG IH1W5 permutation L0 variant="
                    << variant.name
                    << " exact=" << (exact ? "PASS" : "FAIL")
                    << " deterministic="
                    << (variant.deterministic ? "PASS" : "FAIL")
                    << " chunks="
                    << variant.matrix.levelStarts().size() - 1 << '\n';
            }
        }

        const fwgamg::Matrix& continuing =
            problem.continuingMatrices[level];
        Foam::scalarField continuingPsi(continuing.nCells(), 0.0);
        continuing.smooth
        (
            continuingPsi, problem.continuingSources[level], 1, false
        );
        Foam::scalarField naturalContinuingPsi(continuing.nCells());
        for (Foam::label row=0; row<continuing.nCells(); ++row)
        {
            naturalContinuingPsi[continuing.newToOld()[row]] =
                continuingPsi[row];
        }
        continuingSweepExact =
            continuingSweepExact && naturalContinuingPsi == referencePsi;
        std::size_t continuingLevelMismatches = 0;
        for (std::size_t row=0; row<continuing.newToOld().size(); ++row)
        {
            continuingLevelMismatches +=
                continuing.newToOld()[row] != unbounded.newToOld()[row];
        }
        continuingPermutationMismatches += continuingLevelMismatches;
        const fwgamg::Matrix& frontierContinuing =
            problem.frontierContinuingMatrices[level];
        Foam::scalarField frontierContinuingPsi
        (
            frontierContinuing.nCells(), 0.0
        );
        frontierContinuing.smooth
        (
            frontierContinuingPsi,
            problem.frontierContinuingSources[level],
            1,
            false
        );
        Foam::scalarField naturalFrontierContinuingPsi
        (
            frontierContinuing.nCells()
        );
        for (Foam::label row=0; row<frontierContinuing.nCells(); ++row)
        {
            naturalFrontierContinuingPsi
                [frontierContinuing.newToOld()[row]] =
                frontierContinuingPsi[row];
        }
        frontierContinuingSweepExact =
            frontierContinuingSweepExact
         && naturalFrontierContinuingPsi == referencePsi;
        std::size_t frontierContinuingLevelMismatches = 0;
        for
        (
            std::size_t row=0;
            row<frontierContinuing.newToOld().size();
            ++row
        )
        {
            frontierContinuingLevelMismatches +=
                frontierContinuing.newToOld()[row]
             != unbounded.newToOld()[row];
        }
        frontierContinuingPermutationMismatches +=
            frontierContinuingLevelMismatches;
        Foam::label maxNaturalLevelWidth = 0;
        for
        (
            std::size_t naturalLevel=0;
            naturalLevel + 1<unbounded.levelStarts().size();
            ++naturalLevel
        )
        {
            maxNaturalLevelWidth = std::max
            (
                maxNaturalLevelWidth,
                unbounded.levelStarts()[naturalLevel + 1]
              - unbounded.levelStarts()[naturalLevel]
            );
        }
        const bool narrowPermutationExact =
            maxNaturalLevelWidth > 1024
         || frontierContinuingLevelMismatches == 0;
        if (maxNaturalLevelWidth <= 1024)
            ++frontierContinuingNarrowLevels;
        frontierContinuingNarrowExact =
            frontierContinuingNarrowExact && narrowPermutationExact;
        const ChunkJumpStats boundedJumps =
            chunkJumpStats(bounded1024->matrices[level]);
        const ChunkJumpStats continuingJumps = chunkJumpStats(continuing);
        const ChunkJumpStats frontierContinuingJumps =
            chunkJumpStats(frontierContinuing);
        std::cout << "GAMG IH1 permutation L" << level
            << " IH1S1024EqIH1U="
            << (permutationExact ? "PASS" : "FAIL")
            << " IH1S1024LevelStarts="
            << (levelStartsValid ? "PASS" : "FAIL")
            << " IH1W1024VsIH1UPositionMismatches="
            << levelMismatches
            << " IH1C1024VsIH1UPositionMismatches="
            << continuingLevelMismatches
            << " IH1W1024ChunkJumpMedian/P90/P99="
            << boundedJumps.median << '/'
            << boundedJumps.p90 << '/'
            << boundedJumps.p99
            << " IH1C1024ChunkJumpMedian/P90/P99="
            << continuingJumps.median << '/'
            << continuingJumps.p90 << '/'
            << continuingJumps.p99
            << " IH1C2_1024VsIH1UPositionMismatches="
            << frontierContinuingLevelMismatches
            << " IH1C2_1024ChunkJumpMedian/P90/P99="
            << frontierContinuingJumps.median << '/'
            << frontierContinuingJumps.p90 << '/'
            << frontierContinuingJumps.p99
            << " IH1C2EqIH1UWhenMaxNaturalLE1024="
            << (maxNaturalLevelWidth <= 1024
                ? (narrowPermutationExact ? "PASS" : "FAIL")
                : "N/A")
            << '\n';

        const fwgamg::Matrix& natural = problem.natural[level];
        for (Foam::label face=0; face<natural.nFaces(); ++face)
        {
            directOwnerOrderMismatches +=
                natural.directEdgeOwners()[face]
             != natural.lduOrderDirectEdgeOwners()[face];
            directColumnOrderMismatches +=
                natural.directEdgeColumns()[face]
             != natural.lduOrderDirectEdgeColumns()[face];
            directCoefficientOrderMismatches +=
                natural.directEdgeCoeffs()[face]
             != natural.lduOrderDirectEdgeCoeffs()[face];
        }
        Foam::scalarField expected, actual;
        gamg::multiply
        (
            expected,
            problem.baseline.matrices()[level],
            problem.naturalSource[level]
        );
        problem.natural[level].multiply
        (
            actual, problem.naturalSource[level]
        );
        rowDifference = std::max
        (
            rowDifference, maximumDifference(expected, actual)
        );
        problem.natural[level].multiplyFlatEdgeWise
        (
            actual, problem.naturalSource[level]
        );
        flatDifference = std::max
        (
            flatDifference, maximumDifference(expected, actual)
        );
        problem.natural[level].multiplyDirectFlatEdgeWise
        (
            actual, problem.naturalSource[level]
        );
        directExact = directExact && actual == expected;
        directDifference = std::max
        (
            directDifference, maximumDifference(expected, actual)
        );
        problem.natural[level].multiplyLduOrderDirectFlatEdgeWise
        (
            actual, problem.naturalSource[level]
        );
        lduOrderDirectExact = lduOrderDirectExact && actual == expected;
        lduOrderDirectDifference = std::max
        (
            lduOrderDirectDifference, maximumDifference(expected, actual)
        );
        const Foam::scalarField expectedReordered =
            problem.reordered.toFw(expected, level);
        problem.reordered.hierarchy()[level].multiplyLduOrderDirectFlatEdgeWise
        (
            actual, problem.reorderedSource[level]
        );
        reorderedLduOrderDirectDifference = std::max
        (
            reorderedLduOrderDirectDifference,
            maximumDifference(expectedReordered, actual)
        );
        reorderedLduOrderDirectExact =
            reorderedLduOrderDirectExact && actual == expectedReordered;
        for
        (
            const fwgamg::DirectFlatPrefetch mode :
            {
                fwgamg::DirectFlatPrefetch::Field,
                fwgamg::DirectFlatPrefetch::Result,
                fwgamg::DirectFlatPrefetch::FieldAndResult
            }
        )
        {
            for (const Foam::label distance : {64, 128, 256, 512})
            {
                problem.reordered.hierarchy()[level]
                    .multiplyLduOrderDirectFlatEdgeWisePrefetch
                    (
                        actual,
                        problem.reorderedSource[level],
                        mode,
                        distance
                    );
                prefetchDifference = std::max
                (
                    prefetchDifference,
                    maximumDifference(expectedReordered, actual)
                );
            }
        }
        PageAlignedScalars rawField(actual.size());
        PageAlignedScalars rawResult(actual.size());
        std::copy
        (
            problem.reorderedSource[level].begin(),
            problem.reorderedSource[level].end(),
            rawField.data
        );
        problem.reordered.hierarchy()[level]
            .multiplyLduOrderDirectFlatEdgeWiseRaw
            (
                rawResult.data, rawField.data
            );
        Foam::scalarField rawActual(actual.size());
        std::copy
        (
            rawResult.data, rawResult.data + rawActual.size(),
            rawActual.begin()
        );
        rawLduOrderDirectDifference = std::max
        (
            rawLduOrderDirectDifference,
            maximumDifference(expectedReordered, rawActual)
        );
        // Production Index-Kahn matrices no longer construct the obsolete
        // CSR-derived Direct-flat view.  Validate it only when a diagnostic
        // hierarchy explicitly contains that metadata.
        if
        (
            problem.reordered.hierarchy()[level].directEdgeCoeffs().size()
         == static_cast<std::size_t>
            (problem.reordered.hierarchy()[level].nFaces())
        )
        {
            problem.reordered.hierarchy()[level].multiplyDirectFlatEdgeWise
            (
                actual, problem.reorderedSource[level]
            );
            reorderedDirectDifference = std::max
            (
                reorderedDirectDifference,
                maximumDifference(expectedReordered, actual)
            );
        }
        gamg::multiplyOwnerAccumulated
        (
            actual,
            problem.baseline.matrices()[level],
            problem.naturalSource[level]
        );
        lduOwnerAccumulatedDifference = std::max
        (
            lduOwnerAccumulatedDifference,
            maximumDifference(expected, actual)
        );
        problem.natural[level].multiplyDirectFlatOwnerAccumulated
        (
            actual, problem.naturalSource[level]
        );
        directOwnerAccumulatedDifference = std::max
        (
            directOwnerAccumulatedDifference,
            maximumDifference(expected, actual)
        );
        problem.natural[level].multiplyDirectFlatOwnerRunAccumulated
        (
            actual, problem.naturalSource[level]
        );
        directOwnerRunAccumulatedDifference = std::max
        (
            directOwnerRunAccumulatedDifference,
            maximumDifference(expected, actual)
        );
    }
    constexpr double tolerance = 1e-12;
    std::cout << "GAMG IH1 width validation:";
    bool allWidthSweepsExact = true;
    for
    (
        std::size_t variantIndex=0;
        variantIndex<problem.widthSweeps.size();
        ++variantIndex
    )
    {
        allWidthSweepsExact =
            allWidthSweepsExact && widthSweepExact[variantIndex];
        std::cout << " W" << problem.widthSweeps[variantIndex].width
            << "Exact="
            << (widthSweepExact[variantIndex] ? "PASS" : "FAIL");
    }
    allWidthSweepsExact =
        allWidthSweepsExact
     && unboundedSweepExact
     && slicedSweepExact
     && continuingSweepExact
     && frontierContinuingSweepExact;
    std::cout << " IH1UExact="
        << (unboundedSweepExact ? "PASS" : "FAIL")
        << " IH1S1024Exact="
        << (slicedSweepExact ? "PASS" : "FAIL")
        << " IH1C1024Exact="
        << (continuingSweepExact ? "PASS" : "FAIL")
        << " IH1C2_1024Exact="
        << (frontierContinuingSweepExact ? "PASS" : "FAIL")
        << " IH1W2Exact="
        << (orientedSweepExact ? "PASS" : "FAIL")
        << " IH1W3Exact="
        << (slidingWindowSweepExact ? "PASS" : "FAIL");
    for
    (
        std::size_t variantIndex=0;
        variantIndex<problem.adaptiveGapSweeps.size();
        ++variantIndex
    )
    {
        allWidthSweepsExact =
            allWidthSweepsExact && adaptiveGapSweepExact[variantIndex];
        std::cout << ' ' << problem.adaptiveGapSweeps[variantIndex].name
            << "Exact="
            << (adaptiveGapSweepExact[variantIndex] ? "PASS" : "FAIL");
    }
    for
    (
        std::size_t variantIndex=0;
        variantIndex<problem.readyFractionSweeps.size();
        ++variantIndex
    )
    {
        allWidthSweepsExact =
            allWidthSweepsExact && readyFractionSweepExact[variantIndex];
        std::cout << ' ' << problem.readyFractionSweeps[variantIndex].name
            << "Exact="
            << (readyFractionSweepExact[variantIndex] ? "PASS" : "FAIL");
    }
    allWidthSweepsExact =
        allWidthSweepsExact && readyFractionDeterministic;
    if (!problem.readyFractionSweeps.empty())
        std::cout << " IH1W5Deterministic="
            << (readyFractionDeterministic ? "PASS" : "FAIL");
    std::cout << '\n';
    std::cout << "GAMG IH1 permutation total: IH1S1024EqIH1U="
        << (slicedPermutationExact ? "PASS" : "FAIL")
        << " IH1S1024LevelStarts="
        << (slicedLevelStartsValid ? "PASS" : "FAIL")
        << " IH1W1024VsIH1UPositionMismatches="
        << boundedPermutationMismatches
        << " IH1C1024VsIH1UPositionMismatches="
        << continuingPermutationMismatches
        << " IH1C2_1024VsIH1UPositionMismatches="
        << frontierContinuingPermutationMismatches
        << " IH1C2EqIH1UWhenMaxNaturalLE1024="
        << (frontierContinuingNarrowExact ? "PASS" : "FAIL")
        << " IH1C2NarrowLevels="
        << frontierContinuingNarrowLevels
        << " IH1W2ChunkMembership="
        << (orientedChunkMembershipExact ? "PASS" : "FAIL")
        << " IH1W2ReversedChunks="
        << orientedReversedChunks << '/' << orientedChunks
        << " IH1W2FractionReversed="
        << (orientedChunks
            ? static_cast<double>(orientedReversedChunks)/orientedChunks
            : 0.0)
        << '\n';
    std::cout << "GAMG SpMV validation: rowMax=" << rowDifference
        << " flatMax=" << flatDifference
        << " directMax=" << directDifference
        << " directExact=" << (directExact ? "PASS" : "FAIL")
        << " lduOrderDirectMax=" << lduOrderDirectDifference
        << " lduOrderDirectExact="
        << (lduOrderDirectExact ? "PASS" : "FAIL")
        << " reorderedLduOrderDirectMax="
        << reorderedLduOrderDirectDifference
        << " reorderedDirectMax=" << reorderedDirectDifference
        << " rawLduOrderDirectMax=" << rawLduOrderDirectDifference
        << " reorderedLduOrderDirectExact="
        << (reorderedLduOrderDirectExact ? "PASS" : "FAIL")
        << " prefetchMax=" << prefetchDifference
        << " lduOwnerAccumulatedMax=" << lduOwnerAccumulatedDifference
        << " directOwnerAccumulatedMax="
        << directOwnerAccumulatedDifference
        << " directOwnerRunAccumulatedMax="
        << directOwnerRunAccumulatedDifference
        << " directVsLduOrderMismatches(owner/column/coeff)="
        << directOwnerOrderMismatches << '/'
        << directColumnOrderMismatches << '/'
        << directCoefficientOrderMismatches
        << " tolerance=" << tolerance << '\n';
    if
    (
        !allWidthSweepsExact
     || !orientedSweepExact
     || !slidingWindowSweepExact
     || !orientedChunkMembershipExact
     || !slicedPermutationExact
     || !slicedLevelStartsValid
     || !frontierContinuingNarrowExact
     || rowDifference > tolerance
     || flatDifference > tolerance
     || directDifference > tolerance
     || lduOrderDirectDifference > tolerance
     || reorderedLduOrderDirectDifference > tolerance
     || rawLduOrderDirectDifference > tolerance
     || prefetchDifference > tolerance
     // reorderedDirectDifference is reported, not gated: the production
     // CSR-derived edge stream intentionally changes accumulation order.
     || lduOwnerAccumulatedDifference > tolerance
     || directOwnerAccumulatedDifference > tolerance
     || directOwnerRunAccumulatedDifference > tolerance
    ) throw std::runtime_error("GAMG SpMV validation failed");
}

} // namespace

int main(int argc, char** argv)
{
    try
    {
        const std::string mesh = consumeMesh(argc, argv);
        benchmark::Initialize(&argc, argv);
        if (benchmark::ReportUnrecognizedArguments(argc, argv)) return 2;
        if (!permutationDumpDirectory.empty())
        {
            dumpFinePermutations(mesh, permutationDumpDirectory);
            if (permutationDumpOnly)
            {
                benchmark::Shutdown();
                return 0;
            }
        }
        if (coefficientPhaseSweep)
        {
            CoefficientPhaseProblem problem(mesh);
            const double setupSeconds = problem.setup.scheduleSeconds
                + problem.setup.permutationSeconds
                + problem.setup.inversePermutationSeconds
                + problem.setup.matrixPackingSeconds;
            std::cout << "COEFF_PHASE_SETUP mesh=" << benchmarkMeshName
                << " cells=" << problem.matrix.nCells()
                << " faces=" << problem.matrix.nFaces()
                << " ordering=IH1W1024"
                << " setupMs=" << 1000.0*setupSeconds
                << " scheduleMs=" << 1000.0*problem.setup.scheduleSeconds
                << " packingMs=" << 1000.0*problem.setup.matrixPackingSeconds
                << '\n';
            validateCoefficientPhaseProblem(problem);
            prepareCoefficientPhaseHugePages(problem);
            registerCoefficientPhaseBenchmarks(problem);
            benchmark::RunSpecifiedBenchmarks();
            benchmark::Shutdown();
            return 0;
        }
        if (!memoryContextMode.empty())
        {
            runMemoryContextExperiment(mesh);
            return 0;
        }
        if (w5IndexingExperiment)
        {
            if (benchmarkMeshName != "WD_DamBreak_original")
                throw std::runtime_error
                    ("W5 indexing experiment is restricted to WD_DamBreak_original");
            W5IndexingProblem problem(mesh);
            if (!problem.changedFwPositions)
                throw std::runtime_error
                    ("WD L0 fw mapping is identity; natural/fw comparison is inapplicable");
            writeW5IndexingReport(problem);
            std::cout << "W5_INDEXING_VALIDATION mesh=" << benchmarkMeshName
                << " cells=" << problem.w5.nCells()
                << " faces=" << problem.w5.nFaces()
                << " fwChangedPositions=" << problem.changedFwPositions
                << " fwChangedFraction=" << std::setprecision(8)
                << double(problem.changedFwPositions)/problem.w5.nCells()
                << " w5PermutationHash=" << problem.w5Hash
                << " naturalToFwHash=" << problem.naturalToFwHash
                << " fwToNaturalHash=" << problem.fwToNaturalHash
                << " naturalColumnsHash=" << problem.naturalColumnsHash
                << " fwColumnsHash=" << problem.fwColumnsHash
                << " fwOrderingSetupMs=" << problem.fwIndexingSetupMs
                << " w5OrderingSetupMs=" << problem.orderingSetupMs
                << " indexTransformSetupMs=" << problem.mapSetupMs
                << " maxAbsDifference=" << problem.maxAbsDifference
                << " bitwiseEqual=" << (problem.bitwiseEqual ? "PASS" : "FAIL")
                << " validationSweeps=3\n";
            prepareW5IndexingHugePages(problem);
            registerW5IndexingBenchmarks(problem);
            benchmark::RunSpecifiedBenchmarks();
            benchmark::Shutdown();
            return 0;
        }
        if (fixtureReconciliationExperiment)
        {
            const Ih1NaturalProgressionProblem progression(mesh);
            const SmootherProfileProblem profile(mesh);
            validateSmootherProfile(profile);
            runFixtureReconciliation(mesh, profile, progression);
            return 0;
        }
        if (!vtuneSmoother.empty())
        {
            const SmootherProfileProblem problem(mesh);
            validateSmootherProfile(problem);
            prepareProfileHugePages(problem);
            runVtuneSmootherProfile(problem);
            return 0;
        }
        if (w5NaturalPsiExperiment)
        {
            W5NaturalPsiProblem problem(mesh);
            prepareW5NaturalPsiHugePages(problem);
            registerW5NaturalPsiBenchmarks(problem);
            benchmark::RunSpecifiedBenchmarks();
            benchmark::Shutdown();
            return 0;
        }
        if (ih1NaturalProgressionExperiment)
        {
            Ih1NaturalProgressionProblem problem(mesh);
            if (explicitHugePages)
                adviseAndCollapseHugePages("IH1-natural.source", problem.source);
            if (benchmarkLduHugePages)
            {
                adviseAndCollapseHugePages
                    ("benchmark.LDU.lowerAddr", problem.ldu.lowerAddr());
                adviseAndCollapseHugePages
                    ("benchmark.LDU.upperAddr", problem.ldu.upperAddr());
                adviseAndCollapseHugePages
                    ("benchmark.LDU.upper", problem.ldu.upper());
                adviseAndCollapseHugePages
                    ("benchmark.LDU.diag", problem.ldu.diag());
            }
            if (gsIh1WorkspaceRevalidation)
            {
                runGsIh1WorkspaceRevalidation(problem);
                return 0;
            }
            registerIh1NaturalProgressionBenchmarks(problem);
            benchmark::RunSpecifiedBenchmarks();
            benchmark::Shutdown();
            return 0;
        }
        if (ih1w5HierarchyExperiment)
        {
            const Ih1w5HierarchyProblem problem(mesh);
            validateIh1w5Hierarchy(problem);
            writeIh1w5HierarchyDiagnostics(problem);
            printIh1w5HierarchyDiagnostics(problem);
            prepareIh1w5HierarchyHugePages(problem);
            registerIh1w5HierarchyBenchmarks(problem);
            benchmark::RunSpecifiedBenchmarks();
            benchmark::Shutdown();
            return 0;
        }
        if (ih1w5FullSolveExperiment)
        {
            const Ih1w5FullSolveProblem problem(mesh);
            writeIh1w5FullSolveDiagnostics(problem);
            prepareIh1w5FullSolveHugePages(problem);
            registerIh1w5FullSolveBenchmarks
            (
                problem
            );
            benchmark::RunSpecifiedBenchmarks();
            benchmark::Shutdown();
            return 0;
        }
        if (releaseImpactExperiment)
        {
            const ReleaseImpactFocusedProblem problem(mesh);
            validateReleaseImpactFocused(problem);
            writeReleaseImpactTraces(problem);
            printReleaseImpactDiagnostics(problem);
            prepareReleaseImpactHugePages(problem);
            registerReleaseImpactBenchmarks(problem);
            benchmark::RunSpecifiedBenchmarks();
            benchmark::Shutdown();
            return 0;
        }
        if (w4SequenceExperiment)
        {
            if (benchmarkMeshName != "WD_DamBreak_original")
                throw std::runtime_error
                (
                    "W4 sequence experiment is restricted to WD_DamBreak_original"
                );
            const W4SequenceProblem problem(mesh);
            validateW4SequenceProblem(problem);
            writeW4SequenceTraces(problem);
            prepareW4SequenceHugePages(problem);
            registerW4SequenceBenchmarks(problem);
            benchmark::RunSpecifiedBenchmarks();
            benchmark::Shutdown();
            return 0;
        }
        if (ih1w5Experiment || ih1w5OneShotExperiment
         || ih1w4WidthComparison || ih1w4ExtendedRange)
        {
            const Ih1w5FocusedProblem problem(mesh);
            validateIh1w5Focused(problem);
            if (ih1w5OneShotExperiment)
            {
                writeIh1w5OneShotDiagnostics(problem);
                printIh1w5OneShotDiagnostics(problem);
            }
            if (ih1w5Experiment)
            {
                writeIh1w5FocusedChunkTraces(problem);
                printIh1w5FocusedDiagnostics(problem);
            }
            prepareIh1w5FocusedHugePages(problem);
            registerIh1w5FocusedBenchmarks(problem);
            benchmark::RunSpecifiedBenchmarks();
            benchmark::Shutdown();
            return 0;
        }
        const Problem problem(mesh);
        validateSpmv(problem);
        writeIh1w5ChunkTraces(problem);
        printLocality(problem);
        printIh1w5Diagnostics(problem);
        printFlatEdgeSetup(problem);
        prepareHugePages(problem);
        registerLevelBenchmarks(problem);
        benchmark::RunSpecifiedBenchmarks();
        benchmark::Shutdown();
        return 0;
    }
    catch (const std::exception& error)
    {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
}
