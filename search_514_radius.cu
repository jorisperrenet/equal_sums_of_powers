#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cinttypes>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <future>
#include <numeric>
#include <string>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

#define CUDA_OK(x) do { cudaError_t e=(x); if(e!=cudaSuccess) { \
  fprintf(stderr,"CUDA error at %s:%d: %s\n",__FILE__,__LINE__,cudaGetErrorString(e)); exit(2); } } while(0)

// At radius 160000 a pair sum needs 88 bits and each base needs 18 bits.
// Packing the 24 high sum bits and the two bases into one word keeps a pair at
// 16 bytes.  This is important: an ordinary struct with two uint32_t bases is
// padded to 24 bytes by CUDA/C++.
static constexpr int MAX_RADIUS=160000;
static constexpr int HI_BITS=24;
static constexpr int BASE_BITS=18;
static constexpr uint64_t HI_MASK=(1ULL<<HI_BITS)-1;
static constexpr uint64_t BASE_MASK=(1ULL<<BASE_BITS)-1;
struct Pair { uint64_t lo,meta; };
struct Hit { uint32_t a,b,c,d,e; int8_t q; uint8_t pad[3]; };
static_assert(sizeof(Pair)==16,"Pair must remain compact");
static_assert(sizeof(Hit)==24,"Unexpected Hit layout");

__host__ __device__ static uint32_t pair_hi(const Pair &p) {
  return (uint32_t)(p.meta&HI_MASK);
}
__host__ __device__ static uint32_t pair_a(const Pair &p) {
  return (uint32_t)((p.meta>>HI_BITS)&BASE_MASK);
}
__host__ __device__ static uint32_t pair_b(const Pair &p) {
  return (uint32_t)((p.meta>>(HI_BITS+BASE_BITS))&BASE_MASK);
}
static constexpr int E_TILE=8;
static Pair make_pair(unsigned __int128 sum,uint32_t a,uint32_t b) {
  uint64_t hi=(uint64_t)(sum>>64);
  if(hi>HI_MASK || a>BASE_MASK || b>BASE_MASK) {
    fprintf(stderr,"INTERNAL ERROR: packed pair overflow\n"); exit(5);
  }
  return {(uint64_t)sum,hi|((uint64_t)a<<HI_BITS)|
                        ((uint64_t)b<<(HI_BITS+BASE_BITS))};
}

static void radix_sort_pairs(std::vector<Pair> &v) {
  if(v.size()<1000000) {
    std::sort(v.begin(),v.end(),[](const Pair &x,const Pair &y) {
      uint32_t xh=pair_hi(x),yh=pair_hi(y);
      return xh!=yh ? xh<yh : x.lo<y.lo;
    });
    return;
  }
  // Six stable 16-bit LSD passes cover the 64-bit low word and 21-bit high
  // word.  This is linear in the pair count and leaves v as the destination
  // after the even number of passes.
  std::vector<Pair> tmp(v.size());
  Pair *src=v.data(),*dst=tmp.data();
#ifdef _OPENMP
  int threads=std::min(16,omp_get_max_threads());
#else
  int threads=1;
#endif
  std::vector<uint64_t> count((size_t)threads*(1u<<16));
  for(int pass=0;pass<6;pass++) {
    std::fill(count.begin(),count.end(),0);
#ifdef _OPENMP
    #pragma omp parallel num_threads(threads)
#endif
    {
#ifdef _OPENMP
      int tid=omp_get_thread_num();
#else
      int tid=0;
#endif
      size_t begin=v.size()*(size_t)tid/threads;
      size_t finish=v.size()*(size_t)(tid+1)/threads;
      uint64_t *local=count.data()+(size_t)tid*(1u<<16);
      auto digit=[&](const Pair &p) -> uint32_t {
        if(pass<4) return (uint32_t)(p.lo>>(16*pass))&0xffffu;
        return (pair_hi(p)>>(16*(pass-4)))&0xffffu;
      };
      for(size_t i=begin;i<finish;i++) ++local[digit(src[i])];
#ifdef _OPENMP
      #pragma omp barrier
      #pragma omp single
#endif
      {
        uint64_t offset=0;
        for(unsigned d=0;d<(1u<<16);d++) for(int t=0;t<threads;t++) {
          uint64_t &n=count[(size_t)t*(1u<<16)+d];
          uint64_t old=n; n=offset; offset+=old;
        }
      }
#ifdef _OPENMP
      #pragma omp barrier
#endif
      for(size_t i=begin;i<finish;i++) dst[local[digit(src[i])]++]=src[i];
    }
    std::swap(src,dst);
  }
}

__host__ __device__ static int cmp96(uint64_t alo,uint32_t ahi,
                                     uint64_t blo,uint32_t bhi) {
  return ahi<bhi ? -1 : ahi>bhi ? 1 : alo<blo ? -1 : alo>blo ? 1 : 0;
}

__host__ __device__ static uint32_t sum_bin(uint64_t lo,uint32_t hi,int shift) {
  if(shift==0) return (uint32_t)lo;
  if(shift>=64) return hi>>(shift-64);
  return (uint32_t)(((uint64_t)hi<<(64-shift))|(lo>>shift));
}

__device__ static int lower_pair(const Pair *p,int n,uint64_t lo,uint32_t hi,
                                 const int *index,int shift,int bits) {
  int l=0,r=n;
  if(index) {
    uint32_t z=sum_bin(lo,hi,shift),bins=1u<<bits;
    if(z>=bins) return n;
    l=index[z]; r=index[z+1];
  }
  while(l<r) {
    int m=l+(r-l)/2; uint32_t mh=pair_hi(p[m]);
    if(mh<hi || (mh==hi && p[m].lo<lo)) l=m+1;
    else r=m;
  }
  return l;
}

__device__ static bool subtract_sum(uint64_t xlo,uint32_t xhi,
                                    uint64_t ylo,uint32_t yhi,
                                    uint64_t &lo,uint32_t &hi) {
  if(cmp96(xlo,xhi,ylo,yhi)<0) return false;
  lo=xlo-ylo; hi=xhi-yhi-(xlo<ylo); return true;
}

// The resident table contains only second pairs (c,d) for c in one chunk.
// First pairs are generated from their ordinal, so their O(R^2) storage is not
// duplicated.  Chunks are disjoint in c and therefore every a<b<c<d tuple is
// visited exactly once over the complete stage.
__global__ void search_targets(const Pair *seconds,int ns,
                               const Pair *firsts,int nf,
                               const uint64_t *p5lo,const uint32_t *p5hi,
                               int e_first,int e_count,int shell_e_first,int shell_e_last,
                               uint64_t shell_lo,uint32_t shell_hi,
                               uint64_t shell_end_lo,uint32_t shell_end_hi,
                               const int *index,int index_shift,int index_bits,
                               Hit *hits,uint64_t hit_cap,
                               unsigned long long *hit_count) {
  int stride=gridDim.x*blockDim.x;
  for(int i=blockIdx.x*blockDim.x+threadIdx.x;i<nf;i+=stride) {
    Pair first=firsts[i];
    int ee0=(int)blockIdx.y*E_TILE;
    #pragma unroll
    for(int ee=ee0;ee<min(e_count,ee0+E_TILE);ee++) {
      int e=e_first+ee;
      uint64_t e_lo=p5lo[e]; uint32_t e_hi=p5hi[e];
      // All interior fifth-power targets admit Q=-1,0,+1.  Only the two shell
      // boundaries differ.  The previous per-pair modular gate rejected too
      // few actual fifth-power targets to repay its three random mask probes.
      unsigned qmask=e==shell_e_last ? 1u :
                     (e==shell_e_first && shell_lo!=0 ? 6u : 7u);

    uint64_t low_tlo=e_lo; uint32_t low_thi=e_hi;
    if(!low_tlo) { low_tlo=UINT64_MAX; --low_thi; } else --low_tlo;
    uint64_t high_tlo=e_lo+1; uint32_t high_thi=e_hi+(high_tlo==0);
    uint64_t low_lo,center_lo,high_lo; uint32_t low_hi,center_hi,high_hi;
    if(!subtract_sum(high_tlo,high_thi,first.lo,pair_hi(first),high_lo,high_hi)) continue;
    if(!subtract_sum(low_tlo,low_thi,first.lo,pair_hi(first),low_lo,low_hi)) {
      low_lo=0; low_hi=0;
    }
    if(!subtract_sum(e_lo,e_hi,first.lo,pair_hi(first),center_lo,center_hi)) {
      center_lo=0; center_hi=0;
    }
    int j=lower_pair(seconds,ns,low_lo,low_hi,index,index_shift,index_bits);
    for(;j<ns && cmp96(seconds[j].lo,pair_hi(seconds[j]),high_lo,high_hi)<=0;j++) {
      int q=cmp96(seconds[j].lo,pair_hi(seconds[j]),center_lo,center_hi)==0 ? 0 :
            cmp96(seconds[j].lo,pair_hi(seconds[j]),low_lo,low_hi)==0 ? -1 : 1;
      if(!(qmask&(1u<<(q+1)))) continue;
      uint32_t b=pair_b(first),c=pair_a(seconds[j]),d=pair_b(seconds[j]);
      if(b>=c) continue;
      uint64_t z=atomicAdd(hit_count,1ULL);
      if(z<hit_cap) hits[z]={pair_a(first),b,c,d,(uint32_t)e,(int8_t)q,{0,0,0}};
    }
    }
  }
}

static unsigned __int128 pow5(unsigned x) {
  unsigned __int128 y=x,y2=y*y; return y2*y2*y;
}

static void print_hit(const Hit &h) {
  printf("%u^5 + %u^5 + %u^5 + %u^5 = %u^5 %+d\n",
         h.a,h.b,h.c,h.d,h.e,(int)h.q);
}

static void usage(const char *p) {
  fprintf(stderr,
    "Usage: %s [R] [--radius-low L] [--shell-width W] [--table-gib G]\n"
    "          [--second-pair-fraction F] [--hit-cap N]\n"
    "Searches L^5 <= a^5+b^5+c^5+d^5 < R^5 for\n"
    "a^5+b^5+c^5+d^5=e^5+Q, Q in {-1,0,1}, and 0<=a<b<c<d.\n"
    "With no R, continues through successively larger shells up to radius %d.\n"
    "Pair tables are partitioned automatically to honor --table-gib. F is the\n"
    "fraction of pair memory used by the resident second table (default 0.90).\n",p,MAX_RADIUS);
  exit(1);
}

static int search_stage(int radius,int radius_low,double table_gib,
                        double second_pair_fraction,uint64_t hit_cap) {
  if(radius<4 || radius>MAX_RADIUS || radius_low<0 || radius_low>=radius) return 1;
  int B=radius;
  int dev=0; cudaDeviceProp prop{};
  CUDA_OK(cudaGetDeviceProperties(&prop,dev)); CUDA_OK(cudaSetDevice(dev));
  size_t free_b,total_b; CUDA_OK(cudaMemGetInfo(&free_b,&total_b));

  fprintf(stderr,"GPU: %s, VRAM free %.2f GiB; radius shell [%d^5,%d^5), bases 0..%d\n",
          prop.name,free_b/(double)(1ULL<<30),radius_low,radius,B-1);

  // A large direct high-bit index is worthwhile on this random-read-heavy
  // workload: at the benchmark radius it narrows an average lookup bucket
  // from hundreds of pairs to only a few.
  constexpr int INDEX_BITS=27;
  const uint64_t fixed_bytes=((1ULL<<INDEX_BITS)+1)*sizeof(int)
    +(uint64_t)(radius+1)*(sizeof(uint64_t)+sizeof(uint32_t))
    +hit_cap*sizeof(Hit)+sizeof(unsigned long long);
  uint64_t budget_bytes=(uint64_t)(table_gib*(1ULL<<30));
  uint64_t usable_bytes=std::min<uint64_t>(budget_bytes,free_b);
  if(usable_bytes<=fixed_bytes+sizeof(Pair)*1024) {
    fprintf(stderr,"ERROR: %.3f GiB is insufficient for fixed buffers and a pair chunk.\n",
            usable_bytes/(double)(1ULL<<30)); return 3;
  }
  // Use the requested fraction for the resident second table.  The remainder
  // stays resident as the streamed first-pair buffer; together they consume
  // the complete pair portion of --table-gib.
  uint64_t pair_budget=usable_bytes-fixed_bytes;
  uint64_t total_pair_capacity=pair_budget/sizeof(Pair);
  uint64_t first_reserve=std::max<uint64_t>((uint64_t)radius,
    (uint64_t)std::ceil(total_pair_capacity*(1.0-second_pair_fraction)));
  uint64_t max_pairs=std::min<uint64_t>(
    total_pair_capacity>first_reserve ? total_pair_capacity-first_reserve : 0,
    INT32_MAX);
  fprintf(stderr,"GPU second-pair chunk capacity: %" PRIu64
                 " pairs (%.3f GiB; %.1f%% of pair memory; limit %.3f GiB)\n",
          max_pairs,max_pairs*sizeof(Pair)/(double)(1ULL<<30),
          100.0*second_pair_fraction,table_gib);

  std::vector<unsigned __int128> p5(radius+1);
  std::vector<uint64_t> p5lo(radius+1); std::vector<uint32_t> p5hi(radius+1);
  for(int e=0;e<=radius;e++) { auto x=pow5(e); p5[e]=x; p5lo[e]=(uint64_t)x;
    p5hi[e]=(uint32_t)(x>>64); }
  uint64_t *dp5lo=nullptr; uint32_t *dp5hi=nullptr;
  Hit *dh=nullptr; unsigned long long *dc=nullptr;
  CUDA_OK(cudaMalloc(&dp5lo,p5lo.size()*sizeof(uint64_t)));
  CUDA_OK(cudaMalloc(&dp5hi,p5hi.size()*sizeof(uint32_t)));
  CUDA_OK(cudaMemcpy(dp5lo,p5lo.data(),p5lo.size()*sizeof(uint64_t),cudaMemcpyHostToDevice));
  CUDA_OK(cudaMemcpy(dp5hi,p5hi.data(),p5hi.size()*sizeof(uint32_t),cudaMemcpyHostToDevice));
  CUDA_OK(cudaMalloc(&dh,hit_cap*sizeof(Hit))); CUDA_OK(cudaMalloc(&dc,sizeof(*dc)));
  CUDA_OK(cudaMemset(dc,0,sizeof(*dc)));

  unsigned __int128 lo=pow5(radius_low),end=pow5(radius);
  int e_first=std::max(1,radius_low),e_count=radius-e_first+1;
  // Because a<b<c<d, c^5+d^5 is strictly larger than a^5+b^5.
  // Consequently the resident second pair is above half the total.  This
  // makes a thin high-radius shell materially smaller as well as reducing its
  // target count.  It is also below the shell end because the first pair is
  // positive.  Compute exact per-c d ranges once on the host.
  unsigned __int128 second_min=lo/2+1;
  std::vector<int> d_begin(B),d_end(B);
  uint64_t eligible_pairs=0;
  for(int c=2;c<B-1;c++) {
    int l=c+1,r=B;
    while(l<r) { int m=l+(r-l)/2;
      if(p5[c]+p5[m]<second_min) l=m+1; else r=m;
    }
    d_begin[c]=l; r=B;
    while(l<r) { int m=l+(r-l)/2;
      if(p5[c]+p5[m]<end) l=m+1; else r=m;
    }
    d_end[c]=l;
    eligible_pairs+=(uint64_t)(d_end[c]-d_begin[c]);
  }
  uint64_t all_pairs=(uint64_t)B*(B-1)/2;
  fprintf(stderr,"Shell pruning retains %" PRIu64 " of %" PRIu64
                 " second pairs (%.1f%%).\n",eligible_pairs,all_pairs,
          all_pairs?100.0*eligible_pairs/all_pairs:0.0);
  unsigned __int128 first_limit=(end+1)/2;
  std::vector<int> first_row(B);
  uint64_t eligible_firsts=0;
  for(int b=1;b<B;b++) {
    int l=0,r=b;
    while(l<r) { int m=l+(r-l)/2;
      if(p5[m]+p5[b]<first_limit) l=m+1; else r=m;
    }
    first_row[b]=l; eligible_firsts+=l;
  }
  fprintf(stderr,"First-half pruning retains %" PRIu64 " pairs (%.1f%%).\n",
          eligible_firsts,all_pairs?100.0*eligible_firsts/all_pairs:0.0);
  unsigned __int128 pair_max=pow5(B-1)+pow5(B-2);
  int width=0; for(auto x=pair_max;x;x>>=1) ++width;
  int index_shift=std::max(0,width-INDEX_BITS);
  const uint32_t bins=1u<<INDEX_BITS;

  auto started=std::chrono::steady_clock::now(); double gpu_seconds=0;
  unsigned long long reported_count=0;
  size_t accepted=0;
  int chunks=0;
  for(int c0=2;c0<B-1;) {
    int c1=c0; uint64_t np=0;
    while(c1<B-1) {
      uint64_t row=(uint64_t)(d_end[c1]-d_begin[c1]);
      if(np && np+row>max_pairs) break;
      if(row>max_pairs) { fprintf(stderr,"ERROR: pair chunk capacity is too small\n"); return 3; }
      np+=row; ++c1;
    }
    if(!np) { c0=c1; continue; }
    fprintf(stderr,"Chunk %d: c in [%d,%d), %" PRIu64 " second pairs\n",++chunks,c0,c1,np);
    std::vector<Pair> hp; hp.reserve(np);
    for(int c=c0;c<c1;c++) {
      unsigned __int128 pc=p5[c];
      for(int d=d_begin[c];d<d_end[c];d++)
        hp.push_back(make_pair(pc+p5[d],(uint32_t)c,(uint32_t)d));
    }
    radix_sort_pairs(hp);

    std::vector<int> hindex((size_t)bins+1); size_t ip=0;
    for(uint32_t z=0;z<=bins;z++) {
      while(ip<hp.size() && sum_bin(hp[ip].lo,pair_hi(hp[ip]),index_shift)<z) ++ip;
      hindex[z]=(int)ip;
    }
    Pair *dp=nullptr; int *dindex=nullptr;
    CUDA_OK(cudaMalloc(&dp,hp.size()*sizeof(Pair)));
    CUDA_OK(cudaMalloc(&dindex,hindex.size()*sizeof(int)));
    CUDA_OK(cudaMemcpy(dp,hp.data(),hp.size()*sizeof(Pair),cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(dindex,hindex.data(),hindex.size()*sizeof(int),cudaMemcpyHostToDevice));

    uint64_t first_capacity=(pair_budget-hp.size()*sizeof(Pair))/sizeof(Pair);
    first_capacity=std::min<uint64_t>(first_capacity,INT32_MAX);
    if(first_capacity<(uint64_t)B) {
      fprintf(stderr,"ERROR: insufficient room for a first-pair row\n"); return 3;
    }
    Pair *dfirst=nullptr; CUDA_OK(cudaMalloc(&dfirst,first_capacity*sizeof(Pair)));
    struct FirstBatch { int b0,b1; uint64_t nf; };
    std::vector<FirstBatch> first_batches;
    // A first pair with b>=c1 cannot precede a second pair in this c chunk.
    for(int b0=1;b0<c1;) {
      int b1=b0; uint64_t nf=0;
      while(b1<c1) {
        uint64_t row=(uint64_t)first_row[b1];
        if(nf && nf+row>first_capacity) break;
        nf+=row; ++b1;
      }
      if(!nf) { b0=b1; continue; }
      first_batches.push_back({b0,b1,nf});
      b0=b1;
    }
    auto build_first=[&](FirstBatch batch) {
      std::vector<Pair> hf;
      hf.reserve(batch.nf);
      for(int b=batch.b0;b<batch.b1;b++) for(int a=0;a<first_row[b];a++)
        hf.push_back(make_pair(p5[a]+p5[b],(uint32_t)a,(uint32_t)b));
      // Sorting also keeps neighboring threads on similar binary-search paths,
      // making the resident-table probes substantially more cache-friendly.
      radix_sort_pairs(hf);
      return hf;
    };
    std::future<std::vector<Pair>> next_first;
    if(!first_batches.empty()) next_first=std::async(std::launch::async,build_first,first_batches[0]);
    for(size_t fb=0;fb<first_batches.size();fb++) {
      std::vector<Pair> hf=next_first.get();
      if(fb+1<first_batches.size())
        next_first=std::async(std::launch::async,build_first,first_batches[fb+1]);
      CUDA_OK(cudaMemcpy(dfirst,hf.data(),hf.size()*sizeof(Pair),cudaMemcpyHostToDevice));
      int gx=std::min(65535,(int)((hf.size()+255)/256));
      auto gpu_started=std::chrono::steady_clock::now();
      // gridDim.y is limited to 65535.  Thin continuation shells normally fit
      // in one launch; batching makes a direct 0..160000 request valid.
      for(int eb=e_first;eb<e_first+e_count;eb+=65535) {
        int ec=std::min(65535,e_first+e_count-eb);
        dim3 grid(gx,(ec+E_TILE-1)/E_TILE);
        search_targets<<<grid,256>>>(dp,(int)hp.size(),dfirst,(int)hf.size(),dp5lo,dp5hi,
          eb,ec,e_first,e_first+e_count-1,
          (uint64_t)lo,(uint32_t)(lo>>64),(uint64_t)end,(uint32_t)(end>>64),
          dindex,index_shift,INDEX_BITS,dh,hit_cap,dc);
        CUDA_OK(cudaGetLastError()); CUDA_OK(cudaDeviceSynchronize());
      }
      gpu_seconds+=std::chrono::duration<double>(std::chrono::steady_clock::now()-gpu_started).count();
    }
    // The kernel counter is cumulative. Drain only this chunk's new hits so a
    // long-running search reports verified primitive solutions immediately.
    unsigned long long chunk_count=0;
    CUDA_OK(cudaMemcpy(&chunk_count,dc,sizeof(chunk_count),cudaMemcpyDeviceToHost));
    if(chunk_count>hit_cap) {
      fprintf(stderr,"ERROR: hit buffer overflow (%llu hits, capacity %" PRIu64 ")\n",
              chunk_count,hit_cap);
      return 4;
    }
    if(chunk_count<reported_count) {
      fprintf(stderr,"INTERNAL ERROR: GPU hit counter decreased\n");
      return 5;
    }
    size_t new_count=(size_t)(chunk_count-reported_count);
    std::vector<Hit> new_hits(new_count);
    if(new_count) CUDA_OK(cudaMemcpy(new_hits.data(),dh+reported_count,
                                     new_count*sizeof(Hit),cudaMemcpyDeviceToHost));
    for(const Hit &h:new_hits) {
      unsigned __int128 lhs=pow5(h.a)+pow5(h.b)+pow5(h.c)+pow5(h.d);
      unsigned __int128 rhs=pow5(h.e);
      bool exact=h.q<0 ? lhs+1==rhs : h.q>0 ? lhs==rhs+1 : lhs==rhs;
      if(!exact) {
        fprintf(stderr,"INTERNAL ERROR: GPU produced a non-solution\n");
        return 5;
      }
      unsigned g=0;
      for(unsigned x:{h.a,h.b,h.c,h.d,h.e}) g=std::gcd(g,x);
      if(h.q==0 && g!=1) continue;
      printf("FOUND #%zu after chunk %d: ",++accepted,chunks);
      print_hit(h);
    }
    reported_count=chunk_count;
    fflush(stdout);
    fprintf(stderr,"  chunk %d complete using %d streamed first-pair batch%s; "
                   "%zu new raw hit%s\n",
            chunks,(int)first_batches.size(),first_batches.size()==1?"":"es",
            new_count,new_count==1?"":"s");
    cudaFree(dfirst); cudaFree(dp); cudaFree(dindex);
    c0=c1;
  }

  double seconds=std::chrono::duration<double>(std::chrono::steady_clock::now()-started).count();
  fprintf(stderr,"PROVEN: shell [%d^5,%d^5) complete in %.2fs total (%.2fs GPU search) across %d chunk%s; %zu primitive solution%s.\n",
          radius_low,radius,seconds,gpu_seconds,chunks,chunks==1?"":"s",accepted,accepted==1?"":"s");
  fflush(stdout);

  cudaFree(dp5lo); cudaFree(dp5hi);
  cudaFree(dh); cudaFree(dc);
  return 0;
}

int main(int argc,char **argv) {
  int ceiling=0,start_radius=0,shell_width=0,option_start=1; uint64_t hit_cap=1000000;
  double table_gib=0.75,second_pair_fraction=0.90;
  if(argc>1 && argv[1][0]!='-') {
    ceiling=atoi(argv[1]); option_start=2;
    if(ceiling<4 || ceiling>MAX_RADIUS) usage(argv[0]);
  }
  for(int i=option_start;i<argc;i++) {
    auto value=[&]() { if(++i>=argc) usage(argv[0]); return argv[i]; };
    if(!strcmp(argv[i],"--radius-low") || !strcmp(argv[i],"--start-radius")) start_radius=atoi(value());
    else if(!strcmp(argv[i],"--shell-width")) shell_width=atoi(value());
    else if(!strcmp(argv[i],"--table-gib")) table_gib=atof(value());
    else if(!strcmp(argv[i],"--second-pair-fraction"))
      second_pair_fraction=atof(value());
    else if(!strcmp(argv[i],"--hit-cap")) hit_cap=strtoull(value(),nullptr,0);
    else usage(argv[0]);
  }
  if(!hit_cap || table_gib<=0 || second_pair_fraction<=0 ||
     second_pair_fraction>=1 || start_radius<0 || shell_width<0 ||
     (ceiling && start_radius>=ceiling)) usage(argv[0]);
  int proven=start_radius;
  auto next_radius=[&](int p) {
    int n=shell_width ? p+shell_width : std::max(p+1,(int)std::ceil(p*1.25));
    n=std::min(MAX_RADIUS,n); if(ceiling) n=std::min(ceiling,n); return n;
  };
  int current=proven ? next_radius(proven)
                     : (shell_width ? std::min(ceiling?ceiling:MAX_RADIUS,std::max(4,shell_width))
                                    : (ceiling?std::min(ceiling,64):64));
  for(;;) {
    int rc=search_stage(current,proven,table_gib,second_pair_fraction,hit_cap);
    if(rc) return rc;
    proven=current;
    if(ceiling && proven>=ceiling) return 0;
    if(proven==MAX_RADIUS) return 0;
    current=next_radius(proven);
  }
}

