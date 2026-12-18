// Offline FamilyForge seed adapter for Squares. This program never certifies a win.
// CLI: ff_bridge.exe BOOK.csv|BOOK.bank N SEED FAMILY COUNT NEW_OUTPUT.bin [PARENTS.bin]
// Raw files hold x,y,radians as contiguous little-endian doubles. A bank contains all
// n=1..1000 groups. Parents and outputs contain one or more groups of exactly N poses.
#include "ff_families.hpp"
#include <charconv>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace fs = std::filesystem;
using ff::Layout;
using ff::Pose;
static_assert(std::is_trivially_copyable_v<Pose> && sizeof(Pose) == 24);
static_assert(std::numeric_limits<double>::is_iec559);

static void require(bool cond, const char* why) {
    if (!cond) throw std::runtime_error(why);
}

template<class T>
T number(const char*& begin, const char* end, bool last) {
    T x;
    auto parsed = std::from_chars(begin, end, x);
    require(parsed.ec == std::errc{} &&
            (last ? parsed.ptr == end : parsed.ptr < end && *parsed.ptr == ','),
            "Malformed number or column");
    begin = parsed.ptr + (last ? 0 : 1);
    return x;
}

template<class T>
T argument(const char* s) {
    return number<T>(s, s + std::char_traits<char>::length(s), true);
}

static void validate(const Layout& q, int n) {
    require(q.size() == static_cast<size_t>(n), "Invalid pose count");
    for (auto p : q) {
        require(std::abs(p.x) <= 1000 && std::abs(p.y) <= 1000 &&
                std::abs(p.a) <= 2*ff::PI + 1e-9, "Non-finite or out-of-range pose (radians required)");
    }
}

static void read_binary(std::ifstream& in, Layout& q) {
    require(bool(in.read(reinterpret_cast<char*>(q.data()), q.size()*sizeof(Pose))),
            "Truncated binary data");
}

static ff::MainBank read_bank(const fs::path& path) {
    const bool binary = path.extension() == ".bank";
    require(binary || path.extension() == ".csv", "Expected .csv or .bank");
    std::ifstream in(path, std::ios::binary);
    require(bool(in), "Cannot open input");
    std::string row;
    auto read_line = [&] {
        require(bool(std::getline(in,row)), "Truncated CSV");
        if (!row.empty() && row.back() == '\r') row.pop_back();
    };
    if (binary) {
        require(fs::file_size(path) == 500500*sizeof(Pose), "Invalid bank size");
    } else {
        read_line();
        require(row == "id,n,square_id,x,y,angle", "Expected canonical CSV with angles in radians");
    }
    ff::MainBank bank;
    int id = 0;
    for (int n=1; n<=1000; ++n) {
        Layout q(n);
        if (binary) {
            read_binary(in, q);
        } else {
            for (int j=0; j<n; ++j) {
                read_line();
                const char *cur = row.data(), *end = cur + row.size();
                require(number<int>(cur,end,false) == id++ && number<int>(cur,end,false) == n &&
                        number<int>(cur,end,false) == j, "Invalid CSV indices");
                q[j] = {number<double>(cur,end,false), number<double>(cur,end,false),
                        number<double>(cur,end,true)};
            }
        }
        validate(q,n);
        auto [centered,L] = ff::center_box(q);
        require(L >= std::sqrt(n)-1e-7 && L <= std::ceil(std::sqrt(n))+1e-6,
                "Expected a feasible Squares champion bank");
        bank.sides[n] = L;
        bank.layouts[n] = std::move(centered);
    }
    require(in.peek() == std::char_traits<char>::eof(), "Extra bank rows");
    return bank;
}

int main(int argc, char** argv) try {
    require(argc == 7 || argc == 8, "Usage: ff_bridge BOOK N SEED FAMILY COUNT NEW_OUTPUT [PARENTS]");
    const int n = argument<int>(argv[2]), count = argument<int>(argv[5]);
    const auto seed = argument<uint64_t>(argv[3]);
    const std::string family = argv[4];
    const std::unordered_set<std::string> allowed = {"motif_shell_peel", "motif_step_surgical",
        "motif_param_evolve", "cross_elite_graft", "dual_axis_konig", "soft_triple_konig"};
    require(allowed.count(family), "Unsupported family");
    require(n >= 12 && n <= 1000 && count > 0 && count <= 256, "N or COUNT outside range");
    require(!fs::exists(argv[6]), "Output path already exists");
    auto bank = read_bank(argv[1]);
    std::vector<Layout> parents;
    if (argc == 8) {
        const auto size = fs::file_size(argv[7]), stride = n*sizeof(Pose);
        require(size > 0 && size % stride == 0 && size/stride <= 64, "Invalid parents size");
        std::ifstream in(argv[7], std::ios::binary);
        for (size_t j=0; j<size/stride; ++j) {
            Layout q(n);
            read_binary(in,q);
            validate(q,n);
            parents.push_back(ff::center_box(q).first);
        }
    }
    auto result = ff::generate_family_batch_cpu(family,n,bank.sides.at(n),count,seed,parents,&bank);
    auto& layouts = result.first;
    require(layouts.size() == static_cast<size_t>(count), "Unexpected batch size");
    for (auto& q : layouts) {
        validate(q,n);
        q = ff::center_box(q).first;
    }
    // Only write a fresh file after the complete batch passes the structural checks.
    auto file = std::fopen(argv[6], "wbx");
    require(file != nullptr, "Cannot create output file");
    bool ok = true;
    for (const auto& q : layouts)
        ok = ok && std::fwrite(q.data(), sizeof(Pose), q.size(), file) == q.size();
    require(std::fclose(file) == 0 && ok, "Incomplete write");
    return 0;
} catch (const std::exception& e) {
    std::cerr << "ff_bridge: " << e.what() << "\n";
    return 1;
}
