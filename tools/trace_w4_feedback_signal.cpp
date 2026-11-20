// Ordering-only diagnostic. Calls the production adaptive-gap Index-Kahn
// builder, then replays its emitted chunks to record the search landscape.
#include "PolyMeshReader.H"
#include "WavefrontGaussSeidel.H"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
struct Profile { const char* name; int lo, target, hi; };
constexpr Profile profiles[]={{"W4_A",768,1024,1536},{"W4_B",512,1024,2048},{"W4_C",1024,1024,2048},{"W4_EXT4K",512,1024,4096},{"W4_EXT8K",512,1024,8192}};

double quantile(std::vector<double> values,double q) {
    if(values.empty()) return NAN;
    const auto i=static_cast<std::size_t>(q*(values.size()-1));
    std::nth_element(values.begin(),values.begin()+i,values.end()); return values[i];
}
double avg(const std::vector<double>& v) {
    return v.empty()?NAN:std::accumulate(v.begin(),v.end(),0.0)/v.size();
}
std::string num(double x) {
    if(!std::isfinite(x)) return "NA";
    std::ostringstream s;s<<std::setprecision(10)<<x;return s.str();
}
struct ChunkRecord {
    std::size_t index=0,begin=0,end=0;
    int ready=0,cut=0,gap=0,first=-1,last=-1;
    int effLo=0,effHi=-1,gapLo=0,gapTarget=0,gapHi=0;
    int gapMedian=0,gapP90=0,secondGap=0,candidateCount=0,selectedCount=0;
    int bestGapAfter=-1,bestGapAfterPosition=-1;
    double afterWindowRatio=NAN;
    double tieFraction=NAN,qNominal=NAN,qEffective=NAN,contrastMedian=NAN,contrastP90=NAN;
    bool strict=false,atMaxReady=false;
    std::string category;
    std::array<int,4> quartileMax{{0,0,0,0}};
    int selectedQuartile=-1;
    double rolling8=NAN,rolling32=NAN;
};
std::string cat(const int ready,const Profile& p) {
    if(ready>=p.hi) return "FULL_RANGE_NOMINAL";
    if(ready>p.lo) return "READY_LIMITED";
    return "TOO_SMALL";
}
int quartileFor(const int cut,const int lo,const int hi) {
    if(hi<=lo) return 0;
    return std::min(3,static_cast<int>(4.0*(cut-lo)/(hi-lo+1)));
}
void emitTrace(const std::string& path,const std::string& mesh,const Profile& p,
               std::vector<ChunkRecord>& r) {
    std::ofstream f(path);
    f<<"mesh,profile,chunkIndex,readySizeBefore,minWidth,targetWidth,maxWidth,"
        "effectiveSearchLo,effectiveSearchHi,chosenChunkSize,chosenCut,selectedGap,"
        "firstCell,lastCell,gapAtLower,gapAtTarget,gapAtUpper,medianGap,p90Gap,"
        "secondLargestGap,candidateGapCount,selectedGapTieCount,tieFraction,"
        "gapContrastMedian,gapContrastP90,bestGapInside,bestGapAfterWindow,positionBestGapAfterWindow,ratioAfterInside,"
        "category,fullRangeStrict,readySizeEqualsMax,q_nominal,q_effective,qEffectiveDefined,selectedGapQuartile,"
        "qRolling8,qRolling32,maxGapQ1,maxGapQ2,maxGapQ3,maxGapQ4\n";
    for(const auto& x:r) {
        f<<mesh<<','<<p.name<<','<<x.index<<','<<x.ready<<','<<p.lo<<','<<p.target<<','<<p.hi<<','
         <<x.effLo<<','<<x.effHi<<','<<x.cut<<','<<x.cut<<','<<x.gap<<','<<x.first<<','<<x.last<<','
         <<x.gapLo<<','<<x.gapTarget<<','<<x.gapHi<<','<<x.gapMedian<<','<<x.gapP90<<','<<x.secondGap<<','
         <<x.candidateCount<<','<<x.selectedCount<<','<<num(x.tieFraction)<<','<<num(x.contrastMedian)<<','
         <<num(x.contrastP90)<<','<<x.gap<<','<<x.bestGapAfter<<','<<x.bestGapAfterPosition<<','<<num(x.afterWindowRatio)<<','
         <<x.category<<','<<x.strict<<','<<x.atMaxReady<<','<<num(x.qNominal)<<','<<num(x.qEffective)<<','<<std::isfinite(x.qEffective)<<','<<x.selectedQuartile<<','
         <<num(x.rolling8)<<','<<num(x.rolling32);
        for(int a:x.quartileMax) f<<','<<a;
        f<<'\n';
    }
}
}

int main(int argc,char**argv) try {
    if(argc!=4) { std::cerr<<"usage: trace_w4_feedback_signal <polyMesh> <meshName> <outputDir>\n";return 2; }
    const std::string meshName=argv[2],outDir=argv[3];
    const auto mesh=smootherTest::PolyMeshReader::read(argv[1]);
    const int n=static_cast<int>(mesh.nCells),nf=static_cast<int>(mesh.neighbour.size());
    std::vector<int> ownerStarts(n+1,0);
    for(int x=0;x<nf;++x) ++ownerStarts[mesh.owner[x]+1];
    std::partial_sum(ownerStarts.begin(),ownerStarts.end(),ownerStarts.begin());
    Foam::labelField starts(ownerStarts.begin(),ownerStarts.end());
    Foam::labelField upper(mesh.neighbour.begin(),mesh.neighbour.end());

    for(const auto& p:profiles) {
        const auto order=smootherTest::makeIndexKahnOrderingAdaptiveGap(n,starts,upper,p.lo,p.target,p.hi);
        if(order.newToOld.size()!=static_cast<std::size_t>(n)||order.levelStarts.size()<2)
            throw std::runtime_error("production W4 builder returned invalid ordering");
        std::vector<int> pred(n,0);
        for(int c:mesh.neighbour) ++pred[c];
        std::set<int> ready;
        for(int c=0;c<n;++c) if(pred[c]==0) ready.insert(c);
        std::vector<ChunkRecord> records;
        std::vector<int> sizes;
        std::vector<double> qValues;
        std::size_t full=0,limited=0,small=0,informative=0,flat=0,atMin=0,atMax=0;
        std::array<std::size_t,4> quartileHits{};
        std::array<std::vector<double>,4> quartileMaxSamples;
        std::vector<double> qFull,qInfo,qFlat;
        std::size_t strictCount=0,readyAtMaxCount=0;
        for(std::size_t k=0;k+1<order.levelStarts.size();++k) {
            const int cut=order.levelStarts[k+1]-order.levelStarts[k];
            const int readySize=ready.size();
            if(cut<=0||cut>readySize) throw std::runtime_error("W4 level range exceeds replay ready set");
            ChunkRecord r;r.index=k;r.begin=order.levelStarts[k];r.end=order.levelStarts[k+1];
            r.ready=readySize;r.cut=cut;r.category=cat(readySize,p);r.effLo=p.lo;
            r.effHi=std::min(p.hi,readySize-1);
            r.strict=readySize>p.hi;r.atMaxReady=readySize==p.hi;
            strictCount+=r.strict;readyAtMaxCount+=r.atMaxReady;
            auto it=ready.begin();
            std::vector<int> candidates;
            const int lookAheadHi=std::min(p.hi+256,readySize-1);
            const int inspect=std::min(readySize,std::max(r.effHi,lookAheadHi)+1);
            candidates.reserve(inspect);
            for(int j=0;j<inspect;++j,++it) candidates.push_back(*it);
            std::vector<int> gaps;
            if(readySize>p.lo && r.effHi>=r.effLo) {
                gaps.reserve(r.effHi-r.effLo+1);
                for(int c=r.effLo;c<=r.effHi;++c) gaps.push_back(candidates[c]-candidates[c-1]);
                r.candidateCount=gaps.size();
                r.gapLo=candidates[r.effLo]-candidates[r.effLo-1];
                const int targetCut=std::clamp(p.target,r.effLo,r.effHi);
                r.gapTarget=candidates[targetCut]-candidates[targetCut-1];
                r.gapHi=candidates[r.effHi]-candidates[r.effHi-1];
                r.gapMedian=static_cast<int>(quantile(std::vector<double>(gaps.begin(),gaps.end()),.5));
                r.gapP90=static_cast<int>(quantile(std::vector<double>(gaps.begin(),gaps.end()),.9));
                auto sorted=gaps;std::sort(sorted.begin(),sorted.end());
                r.gap=sorted.back();r.secondGap=sorted.size()>1?sorted[sorted.size()-2]:sorted.back();
                const int selectedGap=candidates[cut]-candidates[cut-1];
                const int firstMax=static_cast<int>(std::find(gaps.begin(),gaps.end(),r.gap)-gaps.begin());
                if(selectedGap!=r.gap || r.effLo+firstMax!=cut)
                    throw std::runtime_error("W4 choice does not match max-gap/earliest-tie semantics");
                r.selectedCount=std::count(gaps.begin(),gaps.end(),r.gap);
                r.tieFraction=double(r.selectedCount)/gaps.size();
                r.contrastMedian=double(r.gap)/std::max(1,r.gapMedian);
                r.contrastP90=double(r.gap)/std::max(1,r.gapP90);
                r.selectedQuartile=quartileFor(cut,r.effLo,r.effHi);
                for(int c=r.effLo;c<=r.effHi;++c) {
                    const int q=quartileFor(c,r.effLo,r.effHi);
                    const int g=candidates[c]-candidates[c-1];
                    r.quartileMax[q]=std::max(r.quartileMax[q],g);
                }
                for(int q=0;q<4;++q) quartileMaxSamples[q].push_back(r.quartileMax[q]);
                if(r.strict && lookAheadHi>p.hi) {
                    for(int c=p.hi+1;c<=lookAheadHi;++c) {
                        const int g=candidates[c]-candidates[c-1];
                        if(g>r.bestGapAfter) { r.bestGapAfter=g;r.bestGapAfterPosition=c; }
                    }
                    if(r.bestGapAfter>=0) r.afterWindowRatio=double(r.bestGapAfter)/std::max(1,r.gap);
                }
            } else {
                r.gap=0;r.gapLo=r.gapTarget=r.gapHi=0;
            }
            r.first=order.newToOld[r.begin];r.last=order.newToOld[r.end-1];
            if(r.first!=*ready.begin()||r.last!=candidates[cut-1])
                throw std::runtime_error("production W4 order/replay mismatch");
            for(int j=0;j<cut;++j) {
                if(order.newToOld[r.begin+j]!=candidates[j])
                    throw std::runtime_error("production W4 selected cells are not ready prefix");
                ready.erase(ready.begin());
            }
            for(int j=0;j<cut;++j) {
                const int cell=order.newToOld[r.begin+j];
                for(int f=ownerStarts[cell];f<ownerStarts[cell+1];++f)
                    if(--pred[mesh.neighbour[f]]==0) ready.insert(mesh.neighbour[f]);
            }
            if(r.category=="FULL_RANGE_NOMINAL") ++full; else if(r.category=="READY_LIMITED") ++limited; else ++small;
            const bool info=r.gap>r.gapMedian && r.gap>1 && r.tieFraction<.25;
            if(r.category=="FULL_RANGE_NOMINAL") {
                r.qNominal=double(cut-p.lo)/std::max(1,p.hi-p.lo);
                if(r.effHi>r.effLo) r.qEffective=double(cut-r.effLo)/(r.effHi-r.effLo);
                qFull.push_back(r.qNominal);qValues.push_back(r.qNominal);
                if(info){++informative;qInfo.push_back(r.qNominal);} else {++flat;qFlat.push_back(r.qNominal);}
                quartileHits[r.selectedQuartile]++;
                atMin+=cut==p.lo;atMax+=cut==p.hi;
            }
            records.push_back(r);sizes.push_back(cut);
        }
        if(!ready.empty()||order.newToOld.size()!=static_cast<std::size_t>(n))
            throw std::runtime_error("W4 replay did not complete");
        int sameHalf=0,pairs=0;std::vector<int> lowerRuns,upperRuns;int run=0,lastHalf=-1;
        for(double q:qFull) {const int h=q>=.5; if(lastHalf>=0){++pairs;sameHalf+=h==lastHalf;} if(h==lastHalf)++run;else{if(run>0)(lastHalf?upperRuns:lowerRuns).push_back(run);run=1;lastHalf=h;}}
        if(run>0)(lastHalf?upperRuns:lowerRuns).push_back(run);
        std::vector<double> rolling8,rolling32;
        for(std::size_t i=0;i<qFull.size();++i) {
            const std::size_t b8=i>7?i-7:0,b32=i>31?i-31:0;
            rolling8.push_back(std::accumulate(qFull.begin()+b8,qFull.begin()+i+1,0.0)/(i-b8+1));
            rolling32.push_back(std::accumulate(qFull.begin()+b32,qFull.begin()+i+1,0.0)/(i-b32+1));
            records[i].rolling8=rolling8.back(); // overwritten below for mixed categories
            records[i].rolling32=rolling32.back();
        }
        // Keep rolling means in chunk-index space, skipping non-full chunks.
        std::size_t qi=0;
        for(auto& r:records) if(r.category=="FULL_RANGE_NOMINAL") {r.rolling8=rolling8[qi];r.rolling32=rolling32[qi++];}
        const std::string tracePath=outDir+"/"+meshName+"_"+p.name+"_chunks.csv";
        emitTrace(tracePath,meshName,p,records);
        std::cerr<<"W4_TRACE_OK mesh="<<meshName<<" profile="<<p.name<<" chunks="<<records.size()
          <<" nominalFull="<<full<<" strictFull="<<strictCount<<" readyEqualsMax="<<readyAtMaxCount
          <<" informative="<<informative<<"\n";
    }
    return 0;
} catch(const std::exception& e) { std::cerr<<"trace error: "<<e.what()<<'\n';return 1; }
