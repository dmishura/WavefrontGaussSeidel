// Streaming exact psi-access locality core.  The event generator is kept
// separate from the statistics sink so further analyses can consume the same
// deterministic access stream without materializing it.
#include <algorithm>
#include <array>
#include <cstdint>
#include <fstream>
#include <functional>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace
{
struct Input
{
    std::uint64_t nCells = 0, nFaces = 0, nInternal = 0;
    std::vector<std::int32_t> owner, neighbour, ih1Order;
};

template<class T> void readExact(std::ifstream& in, std::vector<T>& values)
{
    in.read(reinterpret_cast<char*>(values.data()),
            static_cast<std::streamsize>(values.size()*sizeof(T)));
    if (!in) throw std::runtime_error("truncated binary input");
}

Input readInput(const std::string& path)
{
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot open input: " + path);
    char magic[8]{};
    in.read(magic, sizeof(magic));
    const char expected[8] = {'P','S','I','A','C','C','1','\0'};
    if (!in || !std::equal(magic, magic + 8, expected))
        throw std::runtime_error("invalid psi-access input header");
    Input data;
    in.read(reinterpret_cast<char*>(&data.nCells), sizeof(data.nCells));
    in.read(reinterpret_cast<char*>(&data.nFaces), sizeof(data.nFaces));
    in.read(reinterpret_cast<char*>(&data.nInternal), sizeof(data.nInternal));
    if (!in || !data.nCells || data.nInternal > data.nFaces)
        throw std::runtime_error("invalid psi-access input dimensions");
    data.owner.resize(data.nFaces);
    data.neighbour.resize(data.nInternal);
    data.ih1Order.resize(data.nCells);
    readExact(in, data.owner);
    readExact(in, data.neighbour);
    readExact(in, data.ih1Order);
    if (in.peek() != std::char_traits<char>::eof())
        throw std::runtime_error("unexpected trailing input bytes");
    return data;
}

struct RowGraph
{
    std::vector<std::uint64_t> ownerStart, incomingStart;
    std::vector<std::int32_t> upper, incomingOwner;
};

RowGraph makeRows(const Input& in)
{
    const auto n = static_cast<std::size_t>(in.nCells);
    RowGraph graph;
    graph.ownerStart.assign(n + 1, 0);
    graph.incomingStart.assign(n + 1, 0);
    for (std::size_t f=0; f<in.nInternal; ++f)
    {
        const auto a = in.owner[f], b = in.neighbour[f];
        if (a < 0 || b < 0 || a >= b || static_cast<std::size_t>(b) >= n)
            throw std::runtime_error("invalid internal owner/neighbour");
        ++graph.ownerStart[static_cast<std::size_t>(a) + 1];
        ++graph.incomingStart[static_cast<std::size_t>(b) + 1];
        if (f && in.owner[f] < in.owner[f - 1])
            throw std::runtime_error("internal owners are not face-grouped");
    }
    for (std::size_t c=0; c<n; ++c)
    {
        graph.ownerStart[c + 1] += graph.ownerStart[c];
        graph.incomingStart[c + 1] += graph.incomingStart[c];
    }
    graph.upper.resize(in.nInternal);
    graph.incomingOwner.resize(in.nInternal);
    auto oc = graph.ownerStart, ic = graph.incomingStart;
    for (std::size_t f=0; f<in.nInternal; ++f)
    {
        graph.upper[oc[static_cast<std::size_t>(in.owner[f])]++] = in.neighbour[f];
        graph.incomingOwner[ic[static_cast<std::size_t>(in.neighbour[f])]++] = in.owner[f];
    }
    std::vector<std::uint8_t> seen(n, 0);
    for (const auto c : in.ih1Order)
    {
        if (c < 0 || static_cast<std::size_t>(c) >= n || seen[c]++)
            throw std::runtime_error("IH1 order is not a bijection");
    }
    return graph;
}

struct Access { std::uint32_t cell; bool write; };

// Emit exactly the psi references in one smoother sweep.  GS's LDU lower
// contribution is scattered to bPrime, not psi, so it intentionally emits no
// psi access.  IH1's packed row order is incoming faces then outgoing faces.
template<class Emit>
void forEachPsiAccess(const Input& in, const RowGraph& rows,
                      const std::string& variant, Emit&& emit)
{
    const bool ih1 = variant == "IH1";
    if (!ih1 && variant != "GS") throw std::runtime_error("variant must be GS or IH1");
    const auto n = static_cast<std::size_t>(in.nCells);
    for (std::size_t pos=0; pos<n; ++pos)
    {
        const auto cell = static_cast<std::uint32_t>(ih1 ? in.ih1Order[pos] : pos);
        if (ih1)
        {
            for (auto f=rows.incomingStart[cell]; f<rows.incomingStart[cell + 1]; ++f)
                emit(Access{static_cast<std::uint32_t>(rows.incomingOwner[f]), false}, pos);
            for (auto f=rows.ownerStart[cell]; f<rows.ownerStart[cell + 1]; ++f)
                emit(Access{static_cast<std::uint32_t>(rows.upper[f]), false}, pos);
        }
        else
        {
            for (auto f=rows.ownerStart[cell]; f<rows.ownerStart[cell + 1]; ++f)
                emit(Access{static_cast<std::uint32_t>(rows.upper[f]), false}, pos);
        }
        emit(Access{cell, true}, pos);
    }
}

std::uint64_t priorityFor(std::uint32_t x)
{
    std::uint64_t z = std::uint64_t(x) + 0x9e3779b97f4a7c15ULL;
    z = (z ^ (z >> 30))*0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27))*0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

// Deterministic order-statistic treap keyed by each line's latest event
// position.  Its size is bounded by the number of distinct lines, not trace
// length.  Querying keys newer than the previous occurrence gives exact reuse
// distance in distinct intervening lines.
class LastUseTree
{
    struct Node { std::int32_t left=-1, right=-1, size=1; std::uint64_t key=0, priority=0; };
    std::vector<Node> nodes_;
    std::int32_t root_=-1;
    static std::int32_t size(const std::vector<Node>& n, std::int32_t i)
    { return i < 0 ? 0 : n[static_cast<std::size_t>(i)].size; }
    void fix(std::int32_t i)
    { nodes_[i].size = 1 + size(nodes_, nodes_[i].left) + size(nodes_, nodes_[i].right); }
    std::int32_t merge(std::int32_t a, std::int32_t b)
    {
        if (a < 0) return b;
        if (b < 0) return a;
        if (nodes_[a].priority < nodes_[b].priority)
        { nodes_[a].right=merge(nodes_[a].right,b); fix(a); return a; }
        nodes_[b].left=merge(a,nodes_[b].left); fix(b); return b;
    }
    std::int32_t erase(std::int32_t root, std::uint64_t key)
    {
        if (root < 0) throw std::runtime_error("last-use key missing from tree");
        if (nodes_[root].key == key)
        {
            const auto result=merge(nodes_[root].left,nodes_[root].right);
            nodes_[root].left=nodes_[root].right=-1; nodes_[root].size=1;
            return result;
        }
        if (key < nodes_[root].key) nodes_[root].left=erase(nodes_[root].left,key);
        else nodes_[root].right=erase(nodes_[root].right,key);
        fix(root); return root;
    }
    std::int32_t insert(std::int32_t root, std::int32_t item)
    {
        if (root < 0) return item;
        if (nodes_[item].priority < nodes_[root].priority)
        {
            auto parts=split(root,nodes_[item].key);
            nodes_[item].left=parts.first; nodes_[item].right=parts.second; fix(item); return item;
        }
        if (nodes_[item].key < nodes_[root].key) nodes_[root].left=insert(nodes_[root].left,item);
        else nodes_[root].right=insert(nodes_[root].right,item);
        fix(root); return root;
    }
    std::pair<std::int32_t,std::int32_t> split(std::int32_t root,std::uint64_t key)
    {
        if(root<0) return {-1,-1};
        if(nodes_[root].key<key)
        { auto p=split(nodes_[root].right,key); nodes_[root].right=p.first; fix(root); return {root,p.second}; }
        auto p=split(nodes_[root].left,key); nodes_[root].left=p.second; fix(root); return {p.first,root};
    }
    std::int32_t countGreater(std::int32_t root, std::uint64_t key) const
    {
        if (root < 0) return 0;
        if (nodes_[root].key <= key) return countGreater(nodes_[root].right,key);
        return 1 + size(nodes_,nodes_[root].right) + countGreater(nodes_[root].left,key);
    }
public:
    explicit LastUseTree(std::size_t n) : nodes_(n)
    { for (std::size_t i=0;i<n;++i) nodes_[i].priority=priorityFor(static_cast<std::uint32_t>(i)); }
    std::uint64_t reuseDistance(std::uint32_t id, std::uint64_t now,
                                std::vector<std::int64_t>& last)
    {
        auto& previous=last[id];
        std::uint64_t distance=0;
        if (previous >= 0)
        {
            distance=static_cast<std::uint64_t>(countGreater(root_,static_cast<std::uint64_t>(previous)));
            root_=erase(root_,static_cast<std::uint64_t>(previous));
        }
        auto& node=nodes_[id]; node.key=now; node.left=node.right=-1; node.size=1;
        root_=insert(root_,static_cast<std::int32_t>(id)); previous=static_cast<std::int64_t>(now);
        return distance;
    }
};

std::size_t logBin(std::uint64_t value) { return value == 0 ? 0 : 64-__builtin_clzll(value); }

struct ClassStats
{
    std::uint64_t events=0, reads=0, writes=0, lineTransitions=0, pageTransitions=0;
    std::uint64_t sameLine=0, samePage=0, uniqueLines=0, uniquePages=0;
    std::int64_t previousLine=-1, previousPage=-1;
    std::vector<std::uint8_t> seenLines, seenPages;
    std::vector<std::int64_t> lastLine, lastPage;
    std::vector<std::uint64_t> lineReuseHist, pageReuseHist;
    std::array<std::uint64_t,64> lineLog{}, pageLog{};
    LastUseTree lineTree, pageTree;
    bool exactReuse;
    ClassStats(std::size_t nLines, std::size_t nPages, bool trackExactReuse=true)
    : seenLines(nLines), seenPages(nPages),
      lastLine(trackExactReuse?nLines:0,-1), lastPage(trackExactReuse?nPages:0,-1),
      lineReuseHist(trackExactReuse?nLines+1:0), pageReuseHist(trackExactReuse?nPages+1:0),
      lineTree(trackExactReuse?nLines:0), pageTree(trackExactReuse?nPages:0),
      exactReuse(trackExactReuse) {}
    void add(std::uint32_t cell, bool write, std::uint64_t pos)
    {
        const auto line=cell/8U, page=cell/512U;
        ++events; write ? ++writes : ++reads;
        if (previousLine >= 0)
        { if (previousLine==line) ++sameLine; else ++lineTransitions; }
        if (previousPage >= 0)
        { if (previousPage==page) ++samePage; else ++pageTransitions; }
        previousLine=line; previousPage=page;
        if (!seenLines[line]) { seenLines[line]=1; ++uniqueLines; }
        else if (exactReuse)
        {
            const auto d=lineTree.reuseDistance(line,pos,lastLine);
            ++lineReuseHist[d]; ++lineLog[logBin(d)];
        }
        if (!seenPages[page]) { seenPages[page]=1; ++uniquePages; }
        else if (exactReuse)
        {
            const auto d=pageTree.reuseDistance(page,pos,lastPage);
            ++pageReuseHist[d]; ++pageLog[logBin(d)];
        }
        if (exactReuse && lastLine[line] < 0) lineTree.reuseDistance(line,pos,lastLine);
        if (exactReuse && lastPage[page] < 0) pageTree.reuseDistance(page,pos,lastPage);
    }
};

std::uint64_t percentile(const std::vector<std::uint64_t>& hist, double p)
{
    std::uint64_t total=0; for (auto n:hist) total+=n;
    if (!total) return 0;
    const auto target=static_cast<std::uint64_t>(p*(total-1));
    std::uint64_t cumulative=0;
    for (std::size_t i=0;i<hist.size();++i)
    { cumulative+=hist[i]; if (cumulative>target) return i; }
    return hist.size()-1;
}

struct WindowStats
{
    std::uint64_t samples=0;
    std::vector<std::uint64_t> lineHist, pageHist;
    explicit WindowStats(std::size_t lines,std::size_t pages) : lineHist(lines+1),pageHist(pages+1) {}
    void add(std::uint64_t lines,std::uint64_t pages) { ++samples; ++lineHist[lines]; ++pageHist[pages]; }
};

std::uint64_t histCount(const std::vector<std::uint64_t>& hist)
{ std::uint64_t count=0; for(auto n:hist) count+=n; return count; }
double histMean(const std::vector<std::uint64_t>& hist)
{
    const auto count=histCount(hist); if(!count) return 0.0;
    long double sum=0; for(std::size_t i=0;i<hist.size();++i) sum+=static_cast<long double>(i)*hist[i];
    return static_cast<double>(sum/count);
}
double weightedIndexMean(const std::vector<std::uint64_t>& hist)
{ return histMean(hist); }
std::uint64_t histMax(const std::vector<std::uint64_t>& hist)
{ for(std::size_t i=hist.size();i>0;--i) if(hist[i-1]) return i-1; return 0; }

void writeDistribution(const std::string& path, const std::array<std::uint64_t,64>& line,
                       const std::array<std::uint64_t,64>& page, const std::string& variant,
                       const std::string& group)
{
    std::ofstream out(path,std::ios::app);
    for (std::size_t b=0;b<64;++b)
    {
        if (line[b]) out<<variant<<','<<group<<",cache_line,"<<(b? (1ULL<<(b-1)):0)<<','<<(b? ((1ULL<<b)-1):0)<<','<<line[b]<<'\n';
        if (page[b]) out<<variant<<','<<group<<",page,"<<(b? (1ULL<<(b-1)):0)<<','<<(b? ((1ULL<<b)-1):0)<<','<<page[b]<<'\n';
    }
}

void run(const std::string& inputPath,const std::string& variant,const std::string& outPrefix,
         const std::string& tracePath)
{
    const Input input=readInput(inputPath);
    const RowGraph rows=makeRows(input);
    const auto n=static_cast<std::size_t>(input.nCells);
    const auto nLines=(n+7)/8, nPages=(n+511)/512;
    ClassStats all(nLines,nPages), reads(nLines,nPages,false), writes(nLines,nPages,false);
    const std::array<std::size_t,3> windowSizes{256,1024,4096};
    std::array<WindowStats,3> windows{WindowStats(nLines,nPages),WindowStats(nLines,nPages),WindowStats(nLines,nPages)};
    struct WindowCounter
    {
        std::uint64_t activeLines=0,activePages=0;
        std::vector<std::uint16_t> lineRefs,pageRefs;
        explicit WindowCounter(std::size_t l,std::size_t p):lineRefs(l,0),pageRefs(p,0){}
    };
    std::array<WindowCounter,3> counters{WindowCounter(nLines,nPages),WindowCounter(nLines,nPages),WindowCounter(nLines,nPages)};
    std::vector<std::vector<std::uint32_t>> lineRing(4096),pageRing(4096);
    std::vector<std::uint32_t> rowLines,rowPages;
    std::uint64_t eventPos=0;
    std::ofstream trace;
    if(!tracePath.empty())
    {
        trace.open(tracePath);
        if(!trace) throw std::runtime_error("cannot write trace: "+tracePath);
        trace<<"eventPos,execPos,operation,psiCell,cacheLine,page\n";
    }
    forEachPsiAccess(input,rows,variant,[&](const Access& access,std::size_t row)
    {
        if(trace) trace<<eventPos<<','<<row<<','<<(access.write?"write":"read")<<','<<access.cell<<','<<(access.cell/8U)<<','<<(access.cell/512U)<<'\n';
        all.add(access.cell,access.write,eventPos);
        (access.write?writes:reads).add(access.cell,access.write,eventPos);
        const auto line=access.cell/8U,page=access.cell/512U;
        rowLines.push_back(line); rowPages.push_back(page);
        ++eventPos;
        // The final write in each row closes its access set.
        if (access.write)
        {
            std::sort(rowLines.begin(),rowLines.end()); rowLines.erase(std::unique(rowLines.begin(),rowLines.end()),rowLines.end());
            std::sort(rowPages.begin(),rowPages.end()); rowPages.erase(std::unique(rowPages.begin(),rowPages.end()),rowPages.end());
            const auto slot=row%4096;
            for(std::size_t w=0;w<3;++w) if(row>=windowSizes[w])
            {
                const auto oldSlot=(row-windowSizes[w])%4096;
                for(auto l:lineRing[oldSlot]) if(--counters[w].lineRefs[l]==0) --counters[w].activeLines;
                for(auto p:pageRing[oldSlot]) if(--counters[w].pageRefs[p]==0) --counters[w].activePages;
            }
            lineRing[slot]=rowLines; pageRing[slot]=rowPages;
            for(std::size_t w=0;w<3;++w)
            {
                for(auto l:rowLines) if(counters[w].lineRefs[l]++==0) ++counters[w].activeLines;
                for(auto p:rowPages) if(counters[w].pageRefs[p]++==0) ++counters[w].activePages;
                if(row+1>=windowSizes[w]) windows[w].add(counters[w].activeLines,counters[w].activePages);
            }
            rowLines.clear(); rowPages.clear();
        }
    });

    const std::string jsonPath=outPrefix+"_summary.json";
    std::ofstream json(jsonPath);
    if(!json) throw std::runtime_error("cannot write "+jsonPath);
    const auto writeClass=[&](const char* name,const ClassStats& s)
    {
        json<<"  \""<<name<<"\": {\"events\":"<<s.events<<",\"reads\":"<<s.reads<<",\"writes\":"<<s.writes
            <<",\"readsPerCell\":"<<static_cast<double>(s.reads)/n<<",\"writesPerCell\":"<<static_cast<double>(s.writes)/n
            <<",\"uniqueCacheLines\":"<<s.uniqueLines<<",\"cacheLineTransitionsPer1000\":"<<(s.events?1000.0*s.lineTransitions/s.events:0)
            <<",\"uniqueCacheLinesPerCell\":"<<static_cast<double>(s.uniqueLines)/n
            <<",\"repeatedCacheLineReferences\":"<<(s.events-s.uniqueLines)<<",\"repeatedCacheLineReferencesPerCell\":"<<static_cast<double>(s.events-s.uniqueLines)/n
            <<",\"consecutiveSameCacheLine\":"<<s.sameLine;
        if(s.exactReuse)
            json<<",\"cacheReuseEvents\":"<<histCount(s.lineReuseHist)
                <<",\"cacheReuseMean\":"<<histMean(s.lineReuseHist)
                <<",\"cacheReuseP50\":"<<percentile(s.lineReuseHist,.50)<<",\"cacheReuseP90\":"<<percentile(s.lineReuseHist,.90)
                <<",\"cacheReuseP99\":"<<percentile(s.lineReuseHist,.99);
        else json<<",\"cacheReuseDistance\":null";
        json<<",\"uniquePages\":"<<s.uniquePages
            <<",\"pageTransitionsPer1000\":"<<(s.events?1000.0*s.pageTransitions/s.events:0)
            <<",\"consecutiveSamePage\":"<<s.samePage;
        if(s.exactReuse)
            json<<",\"pageReuseEvents\":"<<histCount(s.pageReuseHist)
                <<",\"pageReuseMean\":"<<histMean(s.pageReuseHist)<<",\"pageReuseP50\":"<<percentile(s.pageReuseHist,.50)
                <<",\"pageReuseP90\":"<<percentile(s.pageReuseHist,.90)<<",\"pageReuseP99\":"<<percentile(s.pageReuseHist,.99);
        else json<<",\"pageReuseDistance\":null";
        json<<"}";
    };
    json<<"{\n  \"variant\":\""<<variant<<"\",\"cells\":"<<n<<",\"faces\":"<<input.nInternal<<",\n";
    writeClass("combined",all); json<<",\n"; writeClass("neighborReads",reads); json<<",\n"; writeClass("currentRowWrites",writes); json<<",\n";
    json<<"  \"currentRowReads\": {\"events\":0,\"note\":\"kernel has no explicit psi[cell] read\"},\n  \"windows\": [\n";
    for(std::size_t w=0;w<3;++w)
    {
        json<<"    {\"rows\":"<<windowSizes[w]<<",\"samples\":"<<windows[w].samples
            <<",\"cacheLinesMean\":"<<weightedIndexMean(windows[w].lineHist)<<",\"cacheLinesP50\":"<<percentile(windows[w].lineHist,.50)<<",\"cacheLinesP90\":"<<percentile(windows[w].lineHist,.90)
            <<",\"cacheLinesP99\":"<<percentile(windows[w].lineHist,.99)
            <<",\"cacheLinesMax\":"<<histMax(windows[w].lineHist)<<",\"pagesMean\":"<<weightedIndexMean(windows[w].pageHist)
            <<",\"pagesP50\":"<<percentile(windows[w].pageHist,.50)<<",\"pagesP90\":"<<percentile(windows[w].pageHist,.90)<<",\"pagesP99\":"<<percentile(windows[w].pageHist,.99)
            <<",\"pagesMax\":"<<histMax(windows[w].pageHist)<<"}"<<(w<2?",":"")<<"\n";
    }
    const std::uint64_t bPrimeReads=variant=="GS" ? input.nCells+input.nInternal : 0;
    const std::uint64_t bPrimeWrites=variant=="GS" ? input.nCells+input.nInternal : 0;
    const std::uint64_t sourceInitReads=variant=="GS" ? input.nCells : 0;
    json<<"  ],\n  \"bPrime\": {\"present\":"<<(variant=="GS"?"true":"false")
        <<",\"logicalReads\":"<<bPrimeReads<<",\"logicalWrites\":"<<bPrimeWrites
        <<",\"logicalBytesRead\":"<<bPrimeReads*sizeof(double)<<",\"logicalBytesWritten\":"<<bPrimeWrites*sizeof(double)
        <<",\"sourceInitializationReads\":"<<sourceInitReads
        <<",\"sourceInitializationBytesRead\":"<<sourceInitReads*sizeof(double)
        <<",\"readWriteOperationsPerCell\":"<<static_cast<double>(bPrimeReads+bPrimeWrites)/n
        <<",\"model\":\"bPrime reads: N row accumulators + F scatter RMW reads; bPrime writes: N source-copy initialization + F scatter writes; source vector contributes N separate initialization reads\"}\n}\n";
    const std::string distPath=outPrefix+"_reuse_distribution.csv";
    {std::ofstream out(distPath);out<<"variant,accessClass,addressSpace,distanceLo,distanceHi,count\n";}
    writeDistribution(distPath,all.lineLog,all.pageLog,variant,"combined");
    writeDistribution(distPath,reads.lineLog,reads.pageLog,variant,"neighborReads");
    writeDistribution(distPath,writes.lineLog,writes.pageLog,variant,"currentRowWrites");
    const std::string windowPath=outPrefix+"_window_distribution.csv";
    {std::ofstream out(windowPath);out<<"variant,windowRows,addressSpace,sizeLo,sizeHi,count\n";}
    for(std::size_t w=0;w<3;++w)
    {
        const auto emit=[&](const std::vector<std::uint64_t>& hist,const char* space)
        {
            std::ofstream out(windowPath,std::ios::app);
            for(std::size_t i=0;i<hist.size();++i) if(hist[i])
            { const auto b=logBin(i); out<<variant<<','<<windowSizes[w]<<','<<space<<','<<(b?(1ULL<<(b-1)):0)<<','<<(b?((1ULL<<b)-1):0)<<','<<hist[i]<<'\n'; }
        };
        emit(windows[w].lineHist,"cache_line"); emit(windows[w].pageHist,"page");
    }
}
}

int main(int argc,char** argv)
{
    try
    {
        if(argc<4 || argc>5) throw std::runtime_error("usage: psi_access_locality_core INPUT.bin GS|IH1 OUTPUT_PREFIX [TRACE.csv]");
        run(argv[1],argv[2],argv[3],argc==5?argv[4]:"");
    }
    catch(const std::exception& error) { std::cerr<<"psi locality core: "<<error.what()<<'\n'; return 2; }
    return 0;
}
