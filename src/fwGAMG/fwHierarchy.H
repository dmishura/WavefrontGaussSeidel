#ifndef SmootherTest_fwHierarchy_H
#define SmootherTest_fwHierarchy_H

#include "GAMGAgglomeration.H"
#include "GAMGControls.H"
#include "fwMatrix.H"

#include <cstdint>
#include <vector>

namespace smootherTest::fwgamg
{

enum class RowOrdering
{
    Natural,
    IndexKahn
};

enum class CoarseRenumbering
{
    None,
    MinimumFineIndex
};

struct HierarchyOptions
{
    Foam::label width = 1024;
    RowOrdering rowOrdering = RowOrdering::IndexKahn;
    CoarseRenumbering coarseRenumbering = CoarseRenumbering::None;
    bool buildFlatEdges = false;
    bool buildDirectFlatEdges = false;
    bool buildNativeFaceOrderDirectEdges = false;
    // Experimental full-solve path: use the existing one-shot W5 ordering
    // only for the first three GAMG levels; all coarser levels stay natural.
    bool w5FirstThreeLevels = false;
};

struct W5LevelDecision
{
    bool enabled = false;
    bool decisionMade = false;
    bool expanded = false;
    Foam::label chunks = 0;
    Foam::label eligibleSamples = 0;
    Foam::label upperEdgeCount = 0;
    Foam::label firstEligibleChunk = -1;
    Foam::label decisionChunk = -1;
    Foam::label processedCellsAtDecision = 0;
    Foam::label finalMaxWidth = 2048;
    std::uint64_t permutationHash = 0;
};

class Hierarchy
{
    gamg::GAMGAgglomeration agglomeration_;
    std::vector<Matrix> matrices_;
    std::vector<Foam::labelField> restrictionMaps_;
    std::vector<Foam::labelField> nativeToAggCells_;
    std::vector<Foam::labelField> aggToNativeCells_;
    std::vector<W5LevelDecision> w5Decisions_;
    std::vector<Matrix> w5Smoothers_;
    std::vector<std::vector<Foam::label>> w5ExecutionRows_;
    std::vector<LevelSetupTiming> w5SetupTiming_;
    std::vector<double> w5SetupWallSeconds_;

public:
    Hierarchy
    (
        const Foam::lduMatrix& matrix,
        const gamg::GAMGControls& controls,
        HierarchyOptions options,
        TimingStats* timing = nullptr
    );

    Hierarchy
    (
        const Foam::lduMatrix& matrix,
        const gamg::GAMGControls& controls,
        Foam::label width,
        TimingStats* timing = nullptr
    )
    :
        Hierarchy
        (
            matrix,
            controls,
            HierarchyOptions
            {
                width, RowOrdering::IndexKahn,
                CoarseRenumbering::None, false, false, false
            },
            timing
        )
    {}

    std::size_t size() const noexcept { return matrices_.size(); }
    const Matrix& operator[](const std::size_t level) const
    {
        return matrices_.at(level);
    }
    const std::vector<Matrix>& matrices() const noexcept { return matrices_; }
    const gamg::GAMGAgglomeration& agglomeration() const noexcept
    {
        return agglomeration_;
    }
    const Foam::labelField& restrictionMap(const std::size_t fineLevel) const
    {
        return restrictionMaps_.at(fineLevel);
    }
    const Foam::labelField& nativeToAggCells(const std::size_t level) const
    {
        return nativeToAggCells_.at(level);
    }
    const Foam::labelField& aggToNativeCells(const std::size_t level) const
    {
        return aggToNativeCells_.at(level);
    }
    const std::vector<W5LevelDecision>& w5Decisions() const noexcept
    {
        return w5Decisions_;
    }
    const std::vector<Foam::label>& w5SmootherOrder
    (const std::size_t level) const
    {
        return w5Smoothers_.at(level).newToOld();
    }
    const std::vector<Foam::label>& w5SmootherLevelStarts
    (const std::size_t level) const
    {
        return w5Smoothers_.at(level).levelStarts();
    }
    const Matrix& w5SmootherMatrix(const std::size_t level) const
    {
        return w5Smoothers_.at(level);
    }
    const std::vector<LevelSetupTiming>& w5SetupTiming() const noexcept
    {
        return w5SetupTiming_;
    }
    const std::vector<double>& w5SetupWallSeconds() const noexcept
    {
        return w5SetupWallSeconds_;
    }

    void smooth
    (
        std::size_t level,
        Foam::scalarField& psi,
        const Foam::scalarField& source,
        Foam::label sweeps,
        bool preSmoothing,
        TimingStats* timing = nullptr
    ) const;

    void restrictField
    (
        Foam::scalarField& coarse,
        const Foam::scalarField& fine,
        std::size_t fineLevel,
        TimingStats* timing = nullptr
    ) const;

    void prolongField
    (
        Foam::scalarField& fine,
        const Foam::scalarField& coarse,
        std::size_t fineLevel,
        TimingStats* timing = nullptr
    ) const;
};

} // namespace smootherTest::fwgamg

#endif
