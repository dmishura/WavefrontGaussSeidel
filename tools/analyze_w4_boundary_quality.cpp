// Offline analysis of saved W4 causal chunk traces. Does not run solver code.
#include "PolyMeshReader.H"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <deque>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace {
using smootherTest::PolyMeshTopology;

std::vector<std::string> split(const std::string& line)
{
    std::vector<std::string> out;
    std::stringstream stream(line);
    std::string item;
    while (std::getline(stream, item, ',')) out.push_back(item);
    return out;
}

std::uint64_t parseU64(const std::string& value)
{
    return std::stoull(value);
}

struct Chunk {
    std::size_t index = 0;
    int ready = 0;
    int requested = 0;
    int actual = 0;
    int first = -1;
    int last = -1;
    int gapPos = -1;
    int gap = 0;
    std::uint64_t membership = 0;
    std::size_t begin = 0;
};

std::vector<Chunk> readTrace(const std::string& path, bool w4)
{
    std::ifstream input(path);
    if (!input) throw std::runtime_error("cannot open trace: " + path);
    std::string line;
    std::getline(input, line);
    const auto header = split(line);
    std::unordered_map<std::string, std::size_t> col;
    for (std::size_t i=0; i<header.size(); ++i) col[header[i]] = i;
    auto get = [&](const std::vector<std::string>& fields, const char* name) {
        auto it = col.find(name);
        if (it == col.end() || it->second >= fields.size())
            throw std::runtime_error(std::string("missing trace column ") + name);
        return fields[it->second];
    };
    std::vector<Chunk> chunks;
    while (std::getline(input, line)) {
        if (line.empty()) continue;
        const auto fields = split(line);
        Chunk c;
        c.index = static_cast<std::size_t>(std::stoull(get(fields, "chunkIndex")));
        c.ready = std::stoi(get(fields, "readySize"));
        c.actual = std::stoi(get(fields, w4 ? "chosenChunkSize" : "actualChunk"));
        c.requested = w4 ? c.actual : std::stoi(get(fields, "requestedChunk"));
        c.first = std::stoi(get(fields, "firstCell"));
        c.last = std::stoi(get(fields, "lastCell"));
        c.membership = parseU64(get(fields, "membershipHash"));
        if (w4) {
            c.gapPos = std::stoi(get(fields, "selectedGapPosition"));
            c.gap = std::stoi(get(fields, "selectedGapValue"));
        }
        chunks.push_back(c);
    }
    return chunks;
}

std::uint64_t fnvLabels(const std::vector<int>& values)
{
    std::uint64_t hash = 1469598103934665603ull;
    for (int value : values) {
        const auto* bytes = reinterpret_cast<const unsigned char*>(&value);
        for (std::size_t i=0; i<sizeof(value); ++i) {
            hash ^= bytes[i];
            hash *= 1099511628211ull;
        }
    }
    return hash;
}

double quantile(std::vector<double> v, double q)
{
    if (v.empty()) return std::numeric_limits<double>::quiet_NaN();
    const std::size_t i = static_cast<std::size_t>(q*(v.size()-1));
    std::nth_element(v.begin(), v.begin()+i, v.end());
    return v[i];
}

double mean(const std::vector<double>& v)
{
    return v.empty() ? std::numeric_limits<double>::quiet_NaN()
                     : std::accumulate(v.begin(), v.end(), 0.0)/v.size();
}

struct TraceRow {
    std::string variant;
    std::size_t pos = 0;
    int row = -1;
    std::size_t chunk = 0;
    int offset = 0;
    int chunkSize = 0;
    std::vector<int> lines;
    int cold32 = 0;
    int cold128 = 0;
};

struct VariantSummary {
    std::string name;
    double runtimeMs = std::numeric_limits<double>::quiet_NaN();
    std::vector<Chunk> chunks;
    std::vector<double> jumps, cold32, cold128, newLines;
    std::vector<double> inside32, inside128;
    // overlap, jaccard, cold-line count 32/128, cold fraction 32/128
    std::vector<std::array<double, 6>> boundaryRows;
    std::array<std::vector<double>, 32> off32, off128, offNew32, offNew128;
};

std::string csvNumber(double x)
{
    if (!std::isfinite(x)) return "NA";
    std::ostringstream out;
    out << std::setprecision(10) << x;
    return out.str();
}

void writeBoundaryCsv(const std::string& path, const VariantSummary& s)
{
    std::ofstream out(path);
    out << "variant,boundaryIndex,execPos,prevLastCell,nextFirstCell,cellBoundaryJump,"
           "prevChunkSize,nextChunkSize,boundaryOverlap,boundaryJaccard,boundaryNewLines,"
           "boundaryColdLines32,boundaryColdFrac32,boundaryColdLines128,boundaryColdFrac128\n";
    for (std::size_t i=1; i<s.chunks.size(); ++i) {
        const Chunk& a=s.chunks[i-1]; const Chunk& b=s.chunks[i];
        const auto& m=s.boundaryRows[i-1];
        const double overlap=m[0], jaccard=m[1], c32=m[4], c128=m[5];
        const int newCount=static_cast<int>(s.newLines[i-1]);
        out << s.name << ',' << i-1 << ',' << b.begin << ',' << a.last << ',' << b.first
            << ',' << std::llabs(static_cast<long long>(b.first)-a.last) << ','
            << a.actual << ',' << b.actual << ',' << overlap << ',' << jaccard << ','
            << newCount << ',' << std::lround(m[2]) << ',' << c32
            << ',' << std::lround(m[3]) << ',' << c128 << '\n';
    }
}

} // namespace

int main(int argc, char** argv)
try
{
    if (argc != 4) {
        std::cerr << "usage: analyze_w4_boundary_quality <polyMesh> <experiment-dir> <output-dir>\n";
        return 2;
    }
    const auto mesh = smootherTest::PolyMeshReader::read(argv[1]);
    const std::string experiment=argv[2], output=argv[3];
    const int n=static_cast<int>(mesh.nCells);
    const int nf=static_cast<int>(mesh.neighbour.size());
    std::vector<int> degree(n,0);
    for (int f=0; f<nf; ++f) { ++degree[mesh.owner[f]]; ++degree[mesh.neighbour[f]]; }
    std::vector<std::size_t> starts(n+1,0);
    for (int c=0; c<n; ++c) starts[c+1]=starts[c]+degree[c];
    std::vector<int> adjacency(starts.back());
    auto cursor=starts;
    std::vector<int> ownerStarts(n+1,0);
    for (int f=0; f<nf; ++f) {
        const int a=mesh.owner[f], b=mesh.neighbour[f];
        adjacency[cursor[a]++]=b; adjacency[cursor[b]++]=a;
        ++ownerStarts[a+1];
    }
    std::partial_sum(ownerStarts.begin(),ownerStarts.end(),ownerStarts.begin());

    const std::vector<std::string> names={
        "W4_B", "W4_SEQUENCE_EXACT", "W4_SEQUENCE_SHIFT_Q1", "W4_SEQUENCE_SHIFT_Q2",
        "W4_SEQUENCE_SHIFT_Q3", "W4_SEQUENCE_REVERSED", "W4_SEQUENCE_SHUFFLE_S1",
        "W4_SEQUENCE_SHUFFLE_S2", "W4_SEQUENCE_SHUFFLE_S3", "W4_SEQUENCE_SORT_ASC",
        "W4_SEQUENCE_SORT_DESC"};
    std::unordered_map<std::string,double> runtime;
    {
        std::ifstream in(experiment+"/summary.csv"); std::string line; std::getline(in,line);
        auto h=split(line); std::unordered_map<std::string,std::size_t> ix;
        for (std::size_t i=0;i<h.size();++i) ix[h[i]]=i;
        while (std::getline(in,line)) {
            auto f=split(line);
            if (ix.count("solver") && ix.count("real_median_seconds"))
                runtime[f[ix["solver"]]]=std::stod(f[ix["real_median_seconds"]])*1000.0;
        }
    }

    std::ofstream summary(output+"/summary.csv");
    summary << "variant,runtimeMs,chunks,boundaryCount,meanChunk,p50Chunk,p90Chunk,"
               "boundaryRatePerMillion,boundaryJumpMean,boundaryJumpP50,boundaryJumpP90,"
               "boundaryJumpP99,boundaryJumpMax,jumpLE64,jumpLE512,jumpLE4096,jumpLE32768,"
               "jumpLE262144,jumpGT262144,boundaryCold32Mean,boundaryCold32P50,boundaryCold32P90,"
               "boundaryCold128Mean,boundaryCold128P50,boundaryCold128P90,boundaryNewLinesMean,"
               "boundaryNewLinesP90,boundaryOverlapMean,boundaryJaccardMean,insideCold32Mean,insideCold128Mean,boundaryPenalty32,"
               "boundaryPenalty128,weightedBoundaryCold32,weightedBoundaryCold128\n";
    std::ofstream profiles(output+"/offset_profile.csv");
    profiles << "variant,offset,samples,coldFrac32Mean,coldFrac32Median,coldFrac128Mean,"
                "coldFrac128Median,newLines32Mean,newLines128Mean\n";
    std::vector<VariantSummary> all;

    for (const auto& name:names) {
        const std::string filename=experiment+"/traces/WD_DamBreak_original_"+name+"_chunk_trace.csv";
        const bool w4=name=="W4_B";
        VariantSummary s; s.name=name; s.runtimeMs=runtime[name];
        s.chunks=readTrace(filename,w4);
        std::vector<int> predecessors(n,0);
        for (int f=0;f<nf;++f) ++predecessors[mesh.neighbour[f]];
        std::set<int> ready;
        for (int c=0;c<n;++c) if (!predecessors[c]) ready.insert(c);
        std::vector<int> execution; execution.reserve(n);
        for (auto& chunk:s.chunks) {
            chunk.begin=execution.size();
            if (static_cast<int>(ready.size())!=chunk.ready || chunk.actual<=0 || chunk.actual>static_cast<int>(ready.size()))
                throw std::runtime_error(name+" ready-size/actual mismatch at chunk "+std::to_string(chunk.index));
            std::vector<int> selected; selected.reserve(chunk.actual);
            auto it=ready.begin();
            for(int k=0;k<chunk.actual;++k) { selected.push_back(*it); it=ready.erase(it); }
            if (selected.front()!=chunk.first || selected.back()!=chunk.last || fnvLabels(selected)!=chunk.membership)
                throw std::runtime_error(name+" trace replay mismatch at chunk "+std::to_string(chunk.index));
            execution.insert(execution.end(),selected.begin(),selected.end());
            for(int cell:selected)
                for(int f=ownerStarts[cell];f<ownerStarts[cell+1];++f) {
                    const int succ=mesh.neighbour[f];
                    if(--predecessors[succ]==0) ready.insert(succ);
                }
        }
        if (!ready.empty() || execution.size()!=mesh.nCells)
            throw std::runtime_error(name+" replay did not cover all cells");

        // Histories contain unique psi cache lines touched by each preceding row.
        const std::size_t lineCount=(mesh.nCells+7)/8;
        std::vector<std::uint16_t> count32(lineCount,0),count128(lineCount,0);
        std::deque<std::vector<int>> hist32,hist128;
        for(std::size_t pos=0;pos<execution.size();++pos) {
            const int row=execution[pos]; std::vector<int> lines;
            for(std::size_t p=starts[row];p<starts[row+1];++p) lines.push_back(adjacency[p]/8);
            std::sort(lines.begin(),lines.end()); lines.erase(std::unique(lines.begin(),lines.end()),lines.end());
            int cold32=0,cold128=0;
            for(int line:lines) { cold32+=count32[line]==0; cold128+=count128[line]==0; }
            const double frac32=lines.empty()?0.0:double(cold32)/lines.size();
            const double frac128=lines.empty()?0.0:double(cold128)/lines.size();
            const auto upper=std::upper_bound(s.chunks.begin(),s.chunks.end(),pos,
                [](std::size_t p,const Chunk& c){return p<c.begin;});
            const std::size_t ci=upper==s.chunks.begin()?0:std::size_t(upper-s.chunks.begin()-1);
            const std::size_t offset=pos-s.chunks[ci].begin;
            if (offset==0 && pos>0) {
                s.cold32.push_back(frac32); s.cold128.push_back(frac128);
                s.boundaryRows.push_back({0,0,double(cold32),double(cold128),frac32,frac128});
            } else if (offset!=0) {
                s.inside32.push_back(frac32); s.inside128.push_back(frac128);
            }
            if(pos>0 && offset<32 && ci>0) {
                s.off32[offset].push_back(frac32); s.off128[offset].push_back(frac128);
                s.offNew32[offset].push_back(cold32); s.offNew128[offset].push_back(cold128);
            }
            for(int line:lines) { ++count32[line]; ++count128[line]; }
            hist32.push_back(lines); hist128.push_back(std::move(lines));
            if(hist32.size()>32) { for(int x:hist32.front()) --count32[x]; hist32.pop_front(); }
            if(hist128.size()>128) { for(int x:hist128.front()) --count128[x]; hist128.pop_front(); }
        }

        std::vector<double> jumps, sizes; std::array<std::size_t,6> jumpBins{};
        for(const auto& c:s.chunks) sizes.push_back(c.actual);
        for(std::size_t i=1;i<s.chunks.size();++i) {
            const auto& a=s.chunks[i-1]; const auto& b=s.chunks[i];
            jumps.push_back(std::llabs(static_cast<long long>(b.first)-a.last));
            const int boundaryRow=execution[b.begin], prevRow=execution[b.begin-1];
            std::vector<int> pl,cl;
            for(std::size_t p=starts[prevRow];p<starts[prevRow+1];++p) pl.push_back(adjacency[p]/8);
            for(std::size_t p=starts[boundaryRow];p<starts[boundaryRow+1];++p) cl.push_back(adjacency[p]/8);
            std::sort(pl.begin(),pl.end());pl.erase(std::unique(pl.begin(),pl.end()),pl.end());
            std::sort(cl.begin(),cl.end());cl.erase(std::unique(cl.begin(),cl.end()),cl.end());
            std::vector<int> intersection; std::set_intersection(pl.begin(),pl.end(),cl.begin(),cl.end(),std::back_inserter(intersection));
            const double ov=cl.empty()?0.0:double(intersection.size())/cl.size();
            const double jac=(pl.size()+cl.size()-intersection.size())?double(intersection.size())/(pl.size()+cl.size()-intersection.size()):0.0;
            s.boundaryRows[i-1][0]=ov;s.boundaryRows[i-1][1]=jac;
            std::vector<int> directNew;
            std::set_difference(cl.begin(),cl.end(),pl.begin(),pl.end(),std::back_inserter(directNew));
            s.newLines.push_back(directNew.size());
            const long long d=jumps.back();
            if(d<=64)++jumpBins[0]; if(d<=512)++jumpBins[1]; if(d<=4096)++jumpBins[2];
            if(d<=32768)++jumpBins[3]; if(d<=262144)++jumpBins[4]; if(d>262144)++jumpBins[5];
        }
        const double rate=double(jumps.size())/mesh.nCells*1e6;
        const double b32=mean(s.cold32),b128=mean(s.cold128),i32=mean(s.inside32),i128=mean(s.inside128);
        summary<<name<<','<<csvNumber(s.runtimeMs)<<','<<s.chunks.size()<<','<<jumps.size()<<','
          <<csvNumber(mean(sizes))<<','<<csvNumber(quantile(sizes,.5))<<','<<csvNumber(quantile(sizes,.9))<<','<<csvNumber(rate)<<','
          <<csvNumber(mean(jumps))<<','<<csvNumber(quantile(jumps,.5))<<','<<csvNumber(quantile(jumps,.9))<<','<<csvNumber(quantile(jumps,.99))<<','<<csvNumber(jumps.empty()?NAN:*std::max_element(jumps.begin(),jumps.end()))<<',';
        for(auto count:jumpBins) summary<<csvNumber(jumps.empty()?NAN:double(count)/jumps.size())<<',';
        std::vector<double> overlaps,jaccards;
        for(const auto& boundary:s.boundaryRows) { overlaps.push_back(boundary[0]); jaccards.push_back(boundary[1]); }
        summary<<csvNumber(b32)<<','<<csvNumber(quantile(s.cold32,.5))<<','<<csvNumber(quantile(s.cold32,.9))<<','
          <<csvNumber(b128)<<','<<csvNumber(quantile(s.cold128,.5))<<','<<csvNumber(quantile(s.cold128,.9))<<','
          <<csvNumber(mean(s.newLines))<<','<<csvNumber(quantile(s.newLines,.9))<<','<<csvNumber(mean(overlaps))<<','<<csvNumber(mean(jaccards))<<','<<csvNumber(i32)<<','<<csvNumber(i128)<<','
          <<csvNumber(b32-i32)<<','<<csvNumber(b128-i128)<<','<<csvNumber(rate*b32)<<','<<csvNumber(rate*b128)<<'\n';
        for(int off=0;off<32;++off) {
            profiles<<name<<','<<off<<','<<s.off32[off].size()<<','<<csvNumber(mean(s.off32[off]))<<','<<csvNumber(quantile(s.off32[off],.5))<<','
              <<csvNumber(mean(s.off128[off]))<<','<<csvNumber(quantile(s.off128[off],.5))<<','<<csvNumber(mean(s.offNew32[off]))<<','<<csvNumber(mean(s.offNew128[off]))<<'\n';
        }
        writeBoundaryCsv(output+"/"+name+"_boundaries.csv",s);
        all.push_back(std::move(s));
        std::cerr<<"ANALYZED "<<name<<" chunks="<<all.back().chunks.size()<<" verifiedRows="<<mesh.nCells<<'\n';
    }
    summary.flush();
    summary.close();
    profiles.flush();
    profiles.close();
    // Pearson correlations across these small, non-independent variant samples.
    std::vector<std::vector<double>> corrX(8),corrY(8);
    std::ifstream sin(output+"/summary.csv"); std::string line; std::getline(sin,line);
    const auto sh=split(line); std::unordered_map<std::string,std::size_t> si;
    for(std::size_t i=0;i<sh.size();++i)si[sh[i]]=i;
    const std::array<std::string,8> corrNames={"cellBoundaryJumpP50","cellBoundaryJumpP90","cellBoundaryJumpP99","fractionJumpGT32768","fractionJumpGT262144","boundaryCold32Mean","boundaryCold128Mean","boundaryNewLinesMean"};
    const std::array<std::string,8> fields={"boundaryJumpP50","boundaryJumpP90","boundaryJumpP99","jumpLE32768","jumpGT262144","boundaryCold32Mean","boundaryCold128Mean","boundaryNewLinesMean"};
    std::vector<double> runtimeValues;
    std::vector<std::array<double,8>> metricRows;
    while(std::getline(sin,line)) {
        auto f=split(line); if(f.size()<sh.size() || f[1]=="NA")continue;
        const double rt=std::stod(f[si["runtimeMs"]]); runtimeValues.push_back(rt);
        std::array<double,8> row{};
        for(int j=0;j<8;++j) {
            const double v=std::stod(f[si[fields[j]]]);
            row[j]=j==3?1.0-v:v;
            corrX[j].push_back(rt); corrY[j].push_back(row[j]);
        }
        metricRows.push_back(row);
    }
    std::ofstream correlation(output+"/runtime_correlations.csv");
    correlation<<"metric,n,pearsonR\n";
    for(int j=0;j<8;++j) {
        const auto& x=corrX[j]; const auto& y=corrY[j];
        double mx=mean(x),my=mean(y),num=0,dx=0,dy=0;
        for(std::size_t k=0;k<x.size();++k){num+=(x[k]-mx)*(y[k]-my);dx+=(x[k]-mx)*(x[k]-mx);dy+=(y[k]-my)*(y[k]-my);}
        const double r=(dx>0&&dy>0)?num/std::sqrt(dx*dy):NAN;
        correlation<<corrNames[j]<<','<<x.size()<<','<<csvNumber(r)<<'\n';
    }
    std::ofstream chunksOut(output+"/chunks.csv");
    chunksOut<<"variant,chunkIndex,actualChunk,firstCell,lastCell,execBegin,execEnd,readySize,selectedGapPosition,selectedGapValue\n";
    for(const auto& s:all) for(std::size_t i=0;i<s.chunks.size();++i) {
        const auto& c=s.chunks[i]; chunksOut<<s.name<<','<<i<<','<<c.actual<<','<<c.first<<','<<c.last<<','<<c.begin<<','<<c.begin+c.actual<<','<<c.ready<<','<<c.gapPos<<','<<c.gap<<'\n';
    }
    return 0;
}
catch (const std::exception& e) { std::cerr<<"analysis error: "<<e.what()<<'\n'; return 1; }
