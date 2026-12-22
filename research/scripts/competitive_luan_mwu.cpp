// Merge measured cells by exact expression once per gene. Each tie contributes to
// every target-vs-control U statistic with the same reference counts as SciPy.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

extern "C" void measure_mwu(const float* values, const int* groups, const int* sizes,
                            int genes, int cells, int n_groups, double* output) {
    #pragma omp parallel for schedule(dynamic)
    for (int gene=0; gene<genes; ++gene) {
        const float* column=values+static_cast<size_t>(gene)*cells;
        std::vector<uint64_t> positive;
        std::vector<int> run(n_groups,0), touched;
        std::vector<double> u2(n_groups,0), extra_ties(n_groups,0);
        double reference_ties=0;
        int less=0;
        auto finish_run=[&]() {
            const double controls=run[0];
            reference_ties+=controls*(controls*controls-1);
            for (int k:touched) {
                const double t=run[k];
                if (k!=0) {
                    u2[k]+=t*(2*less+controls);
                    extra_ties[k]+=t*(3*controls*(controls+t)+t*t-1);
                }
                run[k]=0;
            }
            less+=static_cast<int>(controls);
            touched.clear();
        };
        for (int i=0;i<cells;++i) {
            if (column[i]==0) {
                if (run[groups[i]]++==0) touched.push_back(groups[i]);
            } else {
                uint32_t bits;
                std::memcpy(&bits,column+i,sizeof(bits));
                positive.push_back((static_cast<uint64_t>(bits)<<32)|static_cast<uint32_t>(groups[i]));
            }
        }
        finish_run();
        std::sort(positive.begin(),positive.end());
        uint32_t previous=0;
        for (auto key:positive) {
            const uint32_t bits=key>>32;
            if (bits!=previous) {finish_run();previous=bits;}
            const auto k=static_cast<uint32_t>(key);
            if (run[k]++==0) touched.push_back(k);
        }
        finish_run();
        for (int k=1;k<n_groups;++k) {
            const double n=sizes[k],m=sizes[0],N=n+m;
            const double variance=n*m/12*((N+1)-(reference_ties+extra_ties[k])/(N*(N-1)));
            const double z=variance>0 ? (std::abs(u2[k]-n*m)-1)/(2*std::sqrt(variance)) : 0;
            output[static_cast<size_t>(k-1)*genes+gene]=std::min(1.,std::erfc(z/std::sqrt(2.)));
        }
    }
}
