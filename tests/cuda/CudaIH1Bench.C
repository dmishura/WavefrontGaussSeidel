#include "CudaIH1.H"

#include "PolyMeshReader.H"
#include "ScheduleBuilder.H"
#include "WavefrontGaussSeidel.H"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace
{
struct Options
{
    std::filesystem::path mesh;
    std::filesystem::path csv = "analysis-results/cuda-ih1/cuda_ih1_samples.csv";
    int sweeps = 64;
    int repetitions = 7;
    int warmups = 2;
    int threadsPerBlock = 128;
};

Options parse(int argc, char** argv)
{
    Options o;
    for (int i=1; i<argc; ++i)
    {
        const std::string arg(argv[i]);
        const auto value = [&](const char* name)
        {
            if (i + 1 >= argc) throw std::runtime_error(std::string("missing value for ") + name);
            return std::string(argv[++i]);
        };
        if (arg == "--mesh") o.mesh = value("--mesh");
        else if (arg == "--csv") o.csv = value("--csv");
        else if (arg == "--sweeps") o.sweeps = std::stoi(value("--sweeps"));
        else if (arg == "--repetitions") o.repetitions = std::stoi(value("--repetitions"));
        else if (arg == "--warmups") o.warmups = std::stoi(value("--warmups"));
        else if (arg == "--threads-per-block") o.threadsPerBlock = std::stoi(value("--threads-per-block"));
        else if (arg == "--help")
        {
            std::cout << "Usage: cuda_ih1_bench --mesh POLYMESH_DIR [--sweeps N] "
                "[--repetitions N] [--warmups N] [--threads-per-block N] [--csv PATH]\n";
            std::exit(0);
        }
        else throw std::runtime_error("unknown option: " + arg);
    }
    if (o.mesh.empty()) throw std::runtime_error("--mesh is required (directory containing owner/neighbour)");
    if (o.sweeps < 1 || o.repetitions < 1 || o.warmups < 0 || o.threadsPerBlock < 1)
        throw std::runtime_error("invalid sweep, repetition, warmup or block-size value");
    return o;
}

std::uint64_t permutationHash(const std::vector<Foam::label>& permutation)
{
    std::uint64_t hash = UINT64_C(14695981039346656037);
    for (const Foam::label value : permutation)
    {
        std::uint32_t x = static_cast<std::uint32_t>(value);
        for (int b=0; b<4; ++b)
        {
            hash ^= (x >> (8*b)) & 0xffU;
            hash *= UINT64_C(1099511628211);
        }
    }
    return hash;
}

double maxAbsDifference(const Foam::scalarField& a, const Foam::scalarField& b)
{
    if (a.size() != b.size()) throw std::runtime_error("field size mismatch");
    double result = 0;
    for (std::size_t i=0; i<a.size(); ++i)
        result = std::max(result, std::abs(double(a[i]) - double(b[i])));
    return result;
}

double maxRelativeDifference(const Foam::scalarField& a, const Foam::scalarField& b)
{
    if (a.size() != b.size()) throw std::runtime_error("field size mismatch");
    double result = 0;
    for (std::size_t i=0; i<a.size(); ++i)
    {
        const double denominator = std::max({1.0, std::abs(double(a[i])), std::abs(double(b[i]))});
        result = std::max(result, std::abs(double(a[i]) - double(b[i]))/denominator);
    }
    return result;
}

double median(std::vector<double> values)
{
    std::sort(values.begin(), values.end());
    const std::size_t n = values.size();
    return n & 1 ? values[n/2] : (values[n/2 - 1] + values[n/2])*0.5;
}

double cvPercent(const std::vector<double>& values)
{
    const double mean = std::accumulate(values.begin(), values.end(), 0.0)/values.size();
    double variance = 0;
    for (double value : values) variance += (value - mean)*(value - mean);
    variance /= values.size();
    return mean ? std::sqrt(variance)/mean*100.0 : 0.0;
}

double elapsedMs(const std::chrono::steady_clock::time_point start)
{
    return std::chrono::duration<double, std::milli>
        (std::chrono::steady_clock::now() - start).count();
}

void require(bool condition, const std::string& message)
{
    if (!condition) throw std::runtime_error(message);
}

struct Sample
{
    int index;
    double deviceMs;
    double launchWallMs;
    double psiUploadMs;
    double resultDownloadMs;
    double cpuMs;
};
} // namespace

int main(int argc, char** argv)
try
{
    const Options options = parse(argc, argv);
    const auto meshBuildBegin = std::chrono::steady_clock::now();
    const smootherTest::PolyMeshTopology mesh =
        smootherTest::PolyMeshReader::read(options.mesh);
    Foam::lduMatrix matrix = smootherTest::harness::makeMatrix(mesh);
    const double meshAndMatrixMs = elapsedMs(meshBuildBegin);
    const auto scheduleBegin = std::chrono::steady_clock::now();
    auto statistics = smootherTest::harness::constructMinimalWavefronts(mesh);
    require
    (
        smootherTest::harness::validateDependencies(mesh, statistics),
        "IH1 wavefront dependency validation failed"
    );
    const smootherTest::WavefrontSchedule schedule =
        smootherTest::harness::makeWavefrontSchedule(mesh, matrix, statistics);
    const double cpuScheduleMs = elapsedMs(scheduleBegin);
    require(sizeof(Foam::scalar) == sizeof(double), "CUDA IH1 currently requires double scalar");
    require(sizeof(Foam::label) == sizeof(int), "CUDA IH1 currently requires 32-bit labels");
    require(schedule.diag.size() == mesh.nCells, "IH1 diagonal does not cover all cells");

    const auto sourceBuildBegin = std::chrono::steady_clock::now();
    Foam::scalarField exact(mesh.nCells);
    for (Foam::label cell=0; cell<Foam::label(mesh.nCells); ++cell)
    {
        const double position = double(cell)/double(mesh.nCells - 1);
        constexpr double pi = 3.141592653589793238462643383279502884;
        exact[cell] = 1.0 + 0.25*std::sin(2.0*pi*position)
            + 0.1*std::cos(10.0*pi*position);
    }
    const Foam::scalarField source = smootherTest::harness::multiply(matrix, exact);
    const double sourceBuildMs = elapsedMs(sourceBuildBegin);
    Foam::scalarField initialPsi(mesh.nCells);
    for (Foam::label cell=0; cell<Foam::label(mesh.nCells); ++cell)
        initialPsi[cell] = 0.01*std::sin(double(cell)*0.017);

    const auto allocationBegin = std::chrono::steady_clock::now();
    auto* device = smootherTest::cudaIH1::create
    (
        static_cast<int>(mesh.nCells),
        static_cast<int>(schedule.levelStarts.size() - 1),
        static_cast<int>(schedule.coeffs.size())
    );
    const double deviceAllocationMs = elapsedMs(allocationBegin);
    const auto scheduleUploadBegin = std::chrono::steady_clock::now();
    smootherTest::cudaIH1::uploadSchedule
    (
        device,
        reinterpret_cast<const int*>(schedule.levelStarts.data()),
        reinterpret_cast<const int*>(schedule.waveCells.data()),
        reinterpret_cast<const int*>(schedule.rowStarts.data()),
        reinterpret_cast<const int*>(schedule.cols.data()),
        reinterpret_cast<const double*>(schedule.coeffs.data()),
        reinterpret_cast<const double*>(schedule.diag.data())
    );
    const double scheduleUploadMs = elapsedMs(scheduleUploadBegin);
    const auto sourceUploadBegin = std::chrono::steady_clock::now();
    smootherTest::cudaIH1::uploadSource(device, source.data());
    const double sourceUploadMs = elapsedMs(sourceUploadBegin);

    const auto validateSweeps = [&](const int count)
    {
        Foam::scalarField cpu = initialPsi;
        smootherTest::serialGatherSmooth(cpu, source, schedule, count);
        smootherTest::cudaIH1::uploadPsi(device, initialPsi.data());
        smootherTest::cudaIH1::runSweeps(device, count, options.threadsPerBlock);
        Foam::scalarField gpu(mesh.nCells);
        smootherTest::cudaIH1::downloadPsi(device, gpu.data());
        const double absDiff = maxAbsDifference(cpu, gpu);
        const double relDiff = maxRelativeDifference(cpu, gpu);
        std::cout << "correctness sweeps=" << count
            << " maxAbsDiff=" << std::setprecision(17) << absDiff
            << " maxRelDiff=" << relDiff
            << " bitwise=" << (absDiff == 0.0 ? "PASS" : "NO") << '\n';
        require(std::isfinite(absDiff) && absDiff <= 1e-12,
            "CUDA IH1 differs from CPU IH1 by more than 1e-12");
    };
    validateSweeps(1);
    if (options.sweeps != 1) validateSweeps(options.sweeps);

    std::vector<Sample> samples;
    Foam::scalarField cpuPsi(mesh.nCells);
    Foam::scalarField gpuPsi(mesh.nCells);
    for (int warm=0; warm<options.warmups; ++warm)
    {
        smootherTest::cudaIH1::uploadPsi(device, initialPsi.data());
        smootherTest::cudaIH1::runSweeps(device, options.sweeps, options.threadsPerBlock);
        smootherTest::cudaIH1::downloadPsi(device, gpuPsi.data());
    }
    for (int sample=0; sample<options.repetitions; ++sample)
    {
        const auto uploadBegin = std::chrono::steady_clock::now();
        smootherTest::cudaIH1::uploadPsi(device, initialPsi.data());
        const double psiUploadMs = elapsedMs(uploadBegin);

        const auto wallBegin = std::chrono::steady_clock::now();
        const double deviceMs = smootherTest::cudaIH1::runSweeps
            (device, options.sweeps, options.threadsPerBlock);
        const double launchWallMs = elapsedMs(wallBegin);

        const auto downloadBegin = std::chrono::steady_clock::now();
        smootherTest::cudaIH1::downloadPsi(device, gpuPsi.data());
        const double resultDownloadMs = elapsedMs(downloadBegin);

        samples.push_back
        ({sample + 1, deviceMs, launchWallMs, psiUploadMs, resultDownloadMs, 0.0});
    }

    // Keep CPU work out of the GPU sample sequence. The final downloaded
    // state is checked afterwards; all samples execute the same reset/sweep path.
    for (Sample& sample : samples)
    {
        cpuPsi = initialPsi;
        const auto cpuBegin = std::chrono::steady_clock::now();
        smootherTest::serialGatherSmooth(cpuPsi, source, schedule, options.sweeps);
        sample.cpuMs = elapsedMs(cpuBegin);
    }
    require(maxAbsDifference(cpuPsi, gpuPsi) <= 1e-12,
        "timed sample failed CPU/GPU correctness validation");

    if (!options.csv.parent_path().empty())
        std::filesystem::create_directories(options.csv.parent_path());
    std::ofstream csv(options.csv);
    if (!csv) throw std::runtime_error("cannot open CSV output: " + options.csv.string());
    csv << "sample,sweeps,cudaDeviceMs,cudaLaunchAndKernelWallMs,psiUploadMs,resultDownloadMs,cudaSteadyWallTotalMs,cudaColdTotalMs,cpuIH1Ms\n";
    for (const Sample& s : samples)
    {
        const double steady = s.launchWallMs + s.psiUploadMs + s.resultDownloadMs;
        const double cold = deviceAllocationMs + scheduleUploadMs + sourceUploadMs + steady;
        csv << s.index << ',' << options.sweeps << ',' << std::setprecision(12)
            << s.deviceMs << ',' << s.launchWallMs << ',' << s.psiUploadMs << ','
            << s.resultDownloadMs << ',' << steady << ',' << cold << ','
            << s.cpuMs << '\n';
    }

    std::vector<double> deviceTimes, wallTimes, cpuTimes;
    std::vector<double> psiUploadTimes, resultDownloadTimes, steadyTotals;
    for (const Sample& s : samples)
    {
        deviceTimes.push_back(s.deviceMs/options.sweeps);
        wallTimes.push_back(s.launchWallMs/options.sweeps);
        cpuTimes.push_back(s.cpuMs/options.sweeps);
        psiUploadTimes.push_back(s.psiUploadMs);
        resultDownloadTimes.push_back(s.resultDownloadMs);
        steadyTotals.push_back(s.launchWallMs + s.psiUploadMs + s.resultDownloadMs);
    }
    const double mDevice = median(deviceTimes);
    const double mWall = median(wallTimes);
    const double mCpu = median(cpuTimes);
    std::cout << std::fixed << std::setprecision(6)
        << "device=" << smootherTest::cudaIH1::deviceName() << '\n'
        << "mesh=" << options.mesh << " cells=" << mesh.nCells
        << " internalFaces=" << mesh.nInternalFaces()
        << " levels=" << schedule.levelStarts.size() - 1
        << " permutationHash=0x" << std::hex << permutationHash(schedule.waveCells)
        << std::dec << '\n'
        << "meshAndMatrixMs=" << meshAndMatrixMs
        << "CPU_IH1_scheduleBuildMs=" << cpuScheduleMs
        << "sourceBuildMs=" << sourceBuildMs
        << " deviceAllocationMs=" << deviceAllocationMs
        << " scheduleH2DMs=" << scheduleUploadMs
        << " sourceH2DMs=" << sourceUploadMs << '\n'
        << "metric=per_sweep sweepsPerSample=" << options.sweeps
        << " repetitions=" << options.repetitions
        << " threadsPerBlock=" << options.threadsPerBlock << '\n'
        << "CUDA_device_kernel_median_ms_per_sweep=" << mDevice
        << " CV_percent=" << cvPercent(deviceTimes) << '\n'
        << "CUDA_launch_plus_kernel_wall_median_ms_per_sweep=" << mWall
        << " CV_percent=" << cvPercent(wallTimes) << '\n'
        << "H2D_psi_median_ms_per_call=" << median(psiUploadTimes) << '\n'
        << "D2H_psi_median_ms_per_call=" << median(resultDownloadTimes) << '\n'
        << "GPU_steady_total_median_ms_per_call=" << median(steadyTotals) << '\n'
        << "GPU_cold_total_median_ms_per_call="
        << deviceAllocationMs + scheduleUploadMs + sourceUploadMs + median(steadyTotals) << '\n'
        << "CPU_IH1_median_ms_per_sweep=" << mCpu
        << " CV_percent=" << cvPercent(cpuTimes) << '\n'
        << "rawSamples=" << options.csv << '\n';

    smootherTest::cudaIH1::destroy(device);
    return 0;
}
catch (const std::exception& error)
{
    std::cerr << "cuda_ih1_bench: " << error.what() << '\n';
    return 1;
}
