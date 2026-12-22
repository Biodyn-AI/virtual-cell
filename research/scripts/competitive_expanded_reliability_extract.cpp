// Stream the authors' dense gene-by-cell CSV. Keep selected cells on the analysis panel,
// retaining each cell's total over all input genes for the original 10,000 UMI scale.
#include <cstdint>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

using Positions = std::unordered_map<std::string, size_t>;

Positions labels(const std::string& file) {
    std::ifstream input(file);
    if (!input) throw std::runtime_error("Could not open " + file);
    Positions result;
    for (std::string value; std::getline(input, value);) {
        if (!result.emplace(value, result.size()).second) throw std::runtime_error("Duplicate label " + value);
    }
    return result;
}

template<class T> void write_binary(const std::string& file, const std::vector<T>& values) {
    std::ofstream out(file, std::ios::binary);
    out.write(reinterpret_cast<const char*>(values.data()), values.size() * sizeof(T));
    if (!out) throw std::runtime_error("Incomplete write to " + file);
}

int main(int argc, char** argv) {
    if (argc != 2) return 2;
    std::ios::sync_with_stdio(false);
    const std::string dir = std::string(argv[1]) + "/";
    const auto cells = labels(dir + "cells.txt"), genes = labels(dir + "genes.txt");
    std::string line;
    if (!std::getline(std::cin, line) || line[0] != ',') throw std::runtime_error("Missing barcode header");
    std::vector<int> columns;
    std::vector<int> matches(cells.size());
    size_t start = 1;
    while (start <= line.size()) {
        const size_t end = line.find(',', start);
        const auto found = cells.find(line.substr(start, end - start));
        columns.push_back(found == cells.end() ? -1 : static_cast<int>(found->second));
        if (found != cells.end()) ++matches[found->second];
        if (end == std::string::npos) break;
        start = end + 1;
    }
    for (const auto n : matches) if (n != 1) throw std::runtime_error("Barcode did not match uniquely");
    std::vector<uint16_t> counts(genes.size() * cells.size());
    std::vector<uint64_t> totals(cells.size());
    std::vector<uint32_t> multiplicity(genes.size());
    size_t nrows = 0;
    while (std::getline(std::cin, line)) {
        const size_t first_comma = line.find(',');
        const size_t first_colon = line.find(':'), second_colon = line.find(':', first_colon + 1);
        if (second_colon >= first_comma) throw std::runtime_error("Unexpected gene annotation");
        const std::string symbol = line.substr(first_colon + 1, second_colon - first_colon - 1);
        const auto found = genes.find(symbol);
        uint16_t* row = nullptr;
        if (found != genes.end()) {
            ++multiplicity[found->second];
            row = counts.data() + found->second * cells.size();
        }
        const char* cursor = line.c_str() + first_comma + 1;
        for (size_t col = 0; col < columns.size(); ++col) {
            unsigned v = 0;
            if (*cursor < '0' || *cursor > '9') throw std::runtime_error("Missing count");
            do { v = v * 10 + (*cursor++ - '0'); } while (*cursor >= '0' && *cursor <= '9');
            const int selected = columns[col];
            if (selected >= 0) {
                totals[selected] += v;
                if (v > std::numeric_limits<uint16_t>::max()) throw std::runtime_error("Count exceeds 16 bits");
                if (row) row[selected] = static_cast<uint16_t>(v);
            }
            if (col + 1 < columns.size() && *cursor++ != ',') throw std::runtime_error("Unexpected row width");
        }
        if (*cursor != '\0' && *cursor != '\r') throw std::runtime_error("Unexpected trailing count columns");
        ++nrows;
    }
    write_binary(dir + "counts.u16", counts);
    write_binary(dir + "totals.u64", totals);
    write_binary(dir + "multiplicity.u32", multiplicity);
    std::cerr << "Extracted " << cells.size() << " cells across " << nrows << " source rows.\n";
}
