// Reduce column-sorted sparse UMI counts to per-group first and second moments.
// Inactive cells (including every held cell in a pilot pass) contribute nothing.
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>
#include <zlib.h>

std::vector<int> mapping(const char* path) {
    std::ifstream input(path);
    if (!input) throw std::runtime_error("Cannot read axis mapping");
    std::vector<int> values;
    int v;
    while (input >> v) values.push_back(v);
    return values;
}

int main(int argc, char** argv) {
    if (argc != 6) return 1;
    auto genes=mapping(argv[2]), cells=mapping(argv[3]);
    if (genes.empty() || cells.empty()) throw std::runtime_error("Empty matrix axis");
    const int n_genes=*std::max_element(genes.begin(),genes.end())+1;
    const int n_groups=std::stoi(argv[4]);
    if (n_genes < 1 || n_groups < 1) throw std::runtime_error("Empty output panel");
    std::vector<double> sums(n_genes*n_groups),squares(sums.size()),counts(n_groups);
    std::vector<std::pair<int, int>> active;
    gzFile f=gzopen(argv[1],"rb");
    if (!f) throw std::runtime_error("Cannot read source matrix");
    gzbuffer(f,1024*1024);
    char line[1024];
    do{if(!gzgets(f,line,sizeof line))throw std::runtime_error("Missing matrix header");}while(line[0]=='%');
    long nr,nc,nnz;
    if(std::sscanf(line,"%ld %ld %ld",&nr,&nc,&nnz)!=3 || nr!=long(genes.size()) || nc!=long(cells.size()))
        throw std::runtime_error("Source axes disagree");
    int last_col=-1,depth=0;
    long records=0;
    auto finish=[&](){
        if(last_col<0 || cells[last_col]<0 || !depth) return;
        int group=cells[last_col];
        if(group>=n_groups) throw std::runtime_error("Invalid group");
        counts[group]++;
        for(auto entry:active){
            double val=double(entry.second)/depth;
            size_t idx=group*n_genes+entry.first;
            sums[idx]+=val; squares[idx]+=val*val;
        }
    };
    while(gzgets(f,line,sizeof line)){
        char* p=line;
        int row=std::strtol(p,&p,10)-1, col=std::strtol(p,&p,10)-1;
        if(row<0 || row>=nr || col<0 || col<last_col || col>=nc)throw std::runtime_error("Corrupt column-sorted matrix");
        if(col!=last_col){finish();active.clear();depth=0;last_col=col;}
        ++records;
        if(cells[col]<0) continue;
        int count=std::strtol(p,&p,10);
        if(count<0 || (*p!='\n' && *p!='\r' && *p!='\0'))throw std::runtime_error("Expected integer UMI");
        depth+=count;
        if(genes[row]>=0 && count)active.emplace_back(genes[row],count);
    }
    finish();
    if(records!=nnz || gzclose(f)!=Z_OK)throw std::runtime_error("Incomplete matrix");
    std::ofstream out(argv[5],std::ios::binary);
    for(auto* v:{&counts,&sums,&squares})
        out.write(reinterpret_cast<const char*>(v->data()),v->size()*sizeof(double));
    if(!out)throw std::runtime_error("Cannot write moments");
}
