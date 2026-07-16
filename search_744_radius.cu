#include <cuda_runtime.h>
#include <cub/cub.cuh>
#include <cooperative_groups.h>

#include <algorithm>
#include <cinttypes>
#include <cmath>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <numeric>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>
#include <random>

namespace cg = cooperative_groups;


#ifdef LARGE_B_OPT
using SortKey = uint32_t;
using SortValue = uint32_t;
static constexpr int VALID_BANDS=128;
#ifndef BLOOM_LOG_BITS
#define BLOOM_LOG_BITS 23
#endif
static constexpr uint32_t BLOOM_WORDS=1u<<(BLOOM_LOG_BITS-5);
static constexpr uint32_t BLOOM_MASK=(1u<<BLOOM_LOG_BITS)-1;
#else
using SortKey = uint64_t;
using SortValue = uint64_t;
#endif

#define CUDA_OK(x) do { cudaError_t e=(x); if(e!=cudaSuccess) { \
  fprintf(stderr,"CUDA error at %s:%d: %s\n",__FILE__,__LINE__,cudaGetErrorString(e)); exit(2); } } while(0)

static constexpr uint64_t EMPTY = UINT64_MAX;
static constexpr uint64_t LOCKED = UINT64_MAX-1;

struct Hit { uint64_t fp, first, second; };
struct Result { unsigned __int128 sum; uint64_t left, right; };
// Full 96-bit pair sum plus bases.  Keeping hi separate is required above
// B~=3000; the older 20-bit packed high word truncated sums at B=5000..10000.
struct Pair { uint64_t lo; uint32_t hi; uint16_t a,b; };
static constexpr unsigned BASE_BITS = 16;
static constexpr uint64_t BASE_MASK = (1ULL << BASE_BITS) - 1;
__host__ __device__ static uint32_t phi(const Pair &p) { return p.hi; }
__host__ __device__ static unsigned pa(const Pair &p) { return p.a; }
__host__ __device__ static unsigned pb(const Pair &p) { return p.b; }

__device__ __forceinline__ uint64_t mix64(uint64_t x) {
  x ^= x >> 30; x *= 0xbf58476d1ce4e5b9ULL;
  x ^= x >> 27; x *= 0x94d049bb133111ebULL;
  return x ^ (x >> 31);
}

__device__ int lower_pair(const Pair *p,int n,uint64_t lo,uint32_t hi) {
  int l=0,r=n;
  while(l<r) { int m=l+(r-l)/2; uint32_t h=phi(p[m]);
    if(h<hi || (h==hi && p[m].lo<lo)) l=m+1; else r=m;
  } return l;
}
__host__ __device__ static uint32_t sum_bin(uint64_t lo,uint32_t hi,int shift) {
  if(shift>=64) return hi>>(shift-64);
  return (uint32_t)(((uint64_t)hi<<(64-shift))|(lo>>shift));
}
__device__ int lower_pair_indexed(const Pair *p,int n,uint64_t lo,uint32_t hi,
                                  const int *index,int shift,int bits) {
  if(!index) return lower_pair(p,n,lo,hi);
  uint32_t z=sum_bin(lo,hi,shift),bins=1u<<bits;
  if(z>=bins) return n;
  int l=index[z],r=index[z+1];
  while(l<r) { int m=l+(r-l)/2; uint32_t h=phi(p[m]);
    if(h<hi || (h==hi&&p[m].lo<lo)) l=m+1; else r=m;
  }
  return l;
}
__device__ void subtract_pair(uint64_t xlo,uint32_t xhi,const Pair &p,
                              uint64_t &lo,uint32_t &hi,bool &negative) {
  uint32_t ph=phi(p); negative=(xhi<ph || (xhi==ph && xlo<p.lo));
  if(negative){lo=0;hi=0;return;}
  lo=xlo-p.lo; hi=xhi-ph-(xlo<p.lo);
}

// Exact-sum range search. For every first pair, binary searches the sorted pair
// array and visits only second pairs capable of landing in [range_lo,range_hi).
__global__ void generate(const Pair *pairs, int np,
                         const uint32_t *valid,int valid_words,int band_width,
                         const int *pair_index,int index_shift,int index_bits,
                         uint64_t rlo,uint32_t rhi,
                         uint64_t elo,uint32_t ehi,
                         SortKey *keys, SortValue *values,uint64_t *raw_reps,uint64_t capacity,
                         const uint32_t *duplicate_bits,
                         Hit *hits, uint64_t hit_cap,
                         unsigned long long *hit_count,
                         unsigned long long *selected,
                         unsigned long long *table_full) {
  for(int i=blockIdx.x*blockDim.x+threadIdx.x;i<np;i+=gridDim.x*blockDim.x) {
    Pair q=pairs[i]; uint64_t llo,hlo; uint32_t lhi,hhi; bool neglo,neghi;
    subtract_pair(rlo,rhi,q,llo,lhi,neglo);
    subtract_pair(elo,ehi,q,hlo,hhi,neghi);
    int begin=neglo?0:lower_pair_indexed(pairs,np,llo,lhi,pair_index,index_shift,index_bits);
    int end=neghi?0:lower_pair_indexed(pairs,np,hlo,hhi,pair_index,index_shift,index_bits);
    unsigned a=pa(q),b=pb(q);
#ifdef LARGE_B_OPT
    int fw=begin>>5,lw=(end+31)>>5,band=b/band_width;
    for(int w=fw;w<lw;w++) {
      uint32_t todo=valid[(uint64_t)band*valid_words+w];
      if(w==fw) todo&=0xffffffffu<<(begin&31);
      if(w==lw-1 && (end&31)) todo&=(1u<<(end&31))-1;
      while(todo) {
        int j=(w<<5)+(__ffs(todo)-1); todo&=todo-1;
#else
    for(int j=begin;j<end;j++) {
#endif
      Pair s=pairs[j]; unsigned c=pa(s),d=pb(s);
      if(b>=c) continue; // exactly the canonical split a<b<c<d
#ifdef CHEAP_FINGERPRINT
        // Equality of the full sum implies equality of its low word.  The
        // exact verifier below rejects accidental low-word collisions, so a
        // costly 64-bit avalanche hash buys no correctness here.  Avoiding
        // its two native-64 multiplies materially improves Ampere throughput.
        uint64_t sum_lo=q.lo+s.lo;
        SortKey fp=(SortKey)(sum_lo^(sum_lo>>32));
#else
        SortKey fp = (SortKey)mix64(q.lo+s.lo);
#endif
        if(duplicate_bits && !(duplicate_bits[(uint32_t)fp>>5]&(1u<<((uint32_t)fp&31)))) continue;
        cg::coalesced_group g=cg::coalesced_threads();
        uint64_t n=0;
        if(g.thread_rank()==0)
          n=atomicAdd(hit_count,(unsigned long long)g.size());
        n=g.shfl(n,0)+g.thread_rank();
        if(n<capacity) {
          keys[n]=fp;
#ifdef LARGE_B_OPT
          raw_reps[n]=(uint64_t)a|((uint64_t)b<<16)|((uint64_t)c<<32)|((uint64_t)d<<48);
          if(duplicate_bits) {
            values[n]=(uint32_t)n;
          }
#else
          uint64_t rep = (uint64_t)a | ((uint64_t)b<<16) |
                         ((uint64_t)c<<32) | ((uint64_t)d<<48);
          values[n]=rep;
#endif
        }
        else atomicAdd(table_full,1ULL);
#ifdef LARGE_B_OPT
      }
#endif
    }
  }
}

__global__ void mark_duplicate_keys(const SortKey *keys,uint64_t n,uint32_t *bits) {
  for(uint64_t i=(uint64_t)blockIdx.x*blockDim.x+threadIdx.x+1;
      i<n;i+=(uint64_t)gridDim.x*blockDim.x) if(keys[i]==keys[i-1]) {
    uint32_t k=keys[i],h1=k*0x9e3779b1u,h2=(k^(k>>16))*0x85ebca6bu;
    atomicOr(bits+((h1&BLOOM_MASK)>>5),1u<<(h1&31));
    atomicOr(bits+BLOOM_WORDS+((h2&BLOOM_MASK)>>5),1u<<(h2&31));
  }
}

__global__ void filter_duplicate_records(const SortKey *input,uint64_t n,const uint32_t *bits,
                                         SortKey *output,SortValue *indices,uint64_t capacity,
                                         unsigned long long *count,unsigned long long *overflow) {
  for(uint64_t i=(uint64_t)blockIdx.x*blockDim.x+threadIdx.x;i<n;
      i+=(uint64_t)gridDim.x*blockDim.x) {
    SortKey k=input[i];
    uint32_t h1=(uint32_t)k*0x9e3779b1u,h2=((uint32_t)k^((uint32_t)k>>16))*0x85ebca6bu;
    if(!(bits[(h1&BLOOM_MASK)>>5]&(1u<<(h1&31))) ||
       !(bits[BLOOM_WORDS+((h2&BLOOM_MASK)>>5)]&(1u<<(h2&31)))) continue;
    cg::coalesced_group g=cg::coalesced_threads(); uint64_t z=0;
    if(g.thread_rank()==0) z=atomicAdd(count,(unsigned long long)g.size());
    z=g.shfl(z,0)+g.thread_rank();
    if(z<capacity) { output[z]=k; indices[z]=(SortValue)i; }
    else atomicAdd(overflow,1ULL);
  }
}

#ifdef MERGED_BOUNDS
// Adjacent q values are sorted, hence lower_bound(range-q) is monotone.  One
// lane finds the first position in a tile and advances the remaining 255
// positions linearly, replacing roughly 2*log2(np) random reads per q.
__global__ void generate_merged(const Pair *pairs, int np,
                         const uint32_t *valid,int valid_words,int band_width,
                         uint64_t rlo,uint32_t rhi,uint64_t elo,uint32_t ehi,
                         SortKey *keys,SortValue *values,uint64_t *raw_reps,uint64_t capacity,
                         unsigned long long *hit_count,unsigned long long *table_full) {
  __shared__ int sb[256],se[256];
  for(int base=blockIdx.x*256;base<np;base+=gridDim.x*256) {
    int lim=min(256,np-base);
    if(threadIdx.x==0) {
      int bp=0,ep=0;
      for(int t=0;t<lim;t++) {
        Pair q=pairs[base+t]; uint64_t lo; uint32_t hi; bool neg;
        subtract_pair(rlo,rhi,q,lo,hi,neg);
        if(t==0) bp=neg?0:lower_pair(pairs,np,lo,hi);
        else if(neg) bp=0;
        else while(bp>0) { Pair x=pairs[bp-1]; if(phi(x)<hi || (phi(x)==hi&&x.lo<lo)) break; --bp; }
        sb[t]=bp;
        subtract_pair(elo,ehi,q,lo,hi,neg);
        if(t==0) ep=neg?0:lower_pair(pairs,np,lo,hi);
        else if(neg) ep=0;
        else while(ep>0) { Pair x=pairs[ep-1]; if(phi(x)<hi || (phi(x)==hi&&x.lo<lo)) break; --ep; }
        se[t]=ep;
      }
    }
    __syncthreads();
    int t=threadIdx.x;
    if(t<lim) {
      Pair q=pairs[base+t]; unsigned a=pa(q),b=pb(q);
      int begin=sb[t],end=se[t],fw=begin>>5,lw=(end+31)>>5,band=b/band_width;
      for(int w=fw;w<lw;w++) {
        uint32_t todo=valid[(uint64_t)band*valid_words+w];
        if(w==fw) todo&=0xffffffffu<<(begin&31);
        if(w==lw-1 && (end&31)) todo&=(1u<<(end&31))-1;
        while(todo) {
          int j=(w<<5)+(__ffs(todo)-1); todo&=todo-1;
          Pair s=pairs[j]; unsigned c=pa(s),d=pb(s); if(b>=c) continue;
          uint64_t sum_lo=q.lo+s.lo;
          SortKey fp=(SortKey)(sum_lo^(sum_lo>>32));
          uint64_t rep=(uint64_t)a|((uint64_t)b<<16)|((uint64_t)c<<32)|((uint64_t)d<<48);
          cg::coalesced_group g=cg::coalesced_threads(); uint64_t n=0;
          if(g.thread_rank()==0) n=atomicAdd(hit_count,(unsigned long long)g.size());
          n=g.shfl(n,0)+g.thread_rank();
          if(n<capacity){keys[n]=fp;raw_reps[n]=rep;values[n]=(uint32_t)n;}
          else atomicAdd(table_full,1ULL);
        }
      }
    }
    __syncthreads();
  }
}
#endif

#ifdef LARGE_B_OPT
__global__ void build_band_bits(const Pair *pairs,int np,uint32_t *valid,
                                int words,int band_width,int bands) {
  uint64_t z=(uint64_t)blockIdx.x*blockDim.x+threadIdx.x,total=(uint64_t)bands*words;
  for(;z<total;z+=(uint64_t)gridDim.x*blockDim.x) {
    int band=z/words,w=z-(uint64_t)band*words,threshold=band*band_width;
    uint32_t mask=0; int base=w*32;
    #pragma unroll
    for(int k=0;k<32;k++) if(base+k<np && (int)pa(pairs[base+k])>=threshold) mask|=1u<<k;
    valid[z]=mask;
  }
}
#endif

// Emit only adjacent equal-key pairs.  A run of length k yields k-1 edges;
// grouping those edges on the host reconstructs every representation in the
// run while transferring O(collisions), rather than O(records), over PCIe.
__device__ void rep_sum(uint64_t r,const uint64_t *p7lo,const uint32_t *p7hi,
                        uint64_t &lo,uint32_t &hi) {
  lo=0; hi=0;
  #pragma unroll
  for(int k=0;k<4;k++) {
    unsigned x=(r>>(16*k))&65535; uint64_t old=lo; lo+=p7lo[x];
    hi+=p7hi[x]+(lo<old);
  }
}

__global__ void scan_collisions(const SortKey *keys,const SortValue *values,const uint64_t *raw_reps,
                                uint64_t n,const uint64_t *p7lo,const uint32_t *p7hi,
                                Hit *hits,uint64_t hit_cap,
                                unsigned long long *hit_count) {
  for(uint64_t i=(uint64_t)blockIdx.x*blockDim.x+threadIdx.x;
      i<n;i+=(uint64_t)gridDim.x*blockDim.x) {
    if(i && keys[i]==keys[i-1]) continue;
    uint64_t e=i+1; while(e<n && keys[e]==keys[i]) ++e;
    if(e==i+1) continue;
    for(uint64_t a=i;a<e;a++) for(uint64_t b=a+1;b<e;b++) {
#ifndef LARGE_B_OPT
      if(((keys[a]^keys[b])>>32)&0xff) continue;
#endif
      uint64_t al,bl; uint32_t ah,bh;
      uint64_t ra,rb;
#ifdef LARGE_B_OPT
      ra=raw_reps[values[a]]; rb=raw_reps[values[b]];
#else
      ra=values[a]; rb=values[b];
#endif
      rep_sum(ra,p7lo,p7hi,al,ah); rep_sum(rb,p7lo,p7hi,bl,bh);
      if(al==bl && ah==bh) {
        uint64_t z=atomicAdd(hit_count,1ULL);
        if(z<hit_cap) hits[z]={(uint64_t)keys[i],ra,rb};
      }
    }
  }
}

static unsigned __int128 pow7(unsigned x) {
  unsigned __int128 y=x, y2=y*y, y4=y2*y2; return y4*y2*y;
}
static std::string u128(unsigned __int128 x) {
  if (!x) return "0"; std::string s;
  while(x) { s.push_back(char('0'+x%10)); x/=10; }
  std::reverse(s.begin(),s.end()); return s;
}
static long double radius7(unsigned __int128 sum) {
  return std::pow((long double)sum,1.0L/7.0L);
}
static std::string duration(double seconds) {
  if(!std::isfinite(seconds) || seconds<0) return "--";
  uint64_t s=(uint64_t)seconds;
  char b[64];
  if(s>=3600) snprintf(b,sizeof(b),"%" PRIu64 "h %02" PRIu64 "m",s/3600,(s/60)%60);
  else if(s>=60) snprintf(b,sizeof(b),"%" PRIu64 "m %02" PRIu64 "s",s/60,s%60);
  else snprintf(b,sizeof(b),"%" PRIu64 "s",s);
  return b;
}
static void unpack(uint64_t r, unsigned q[4]) {
  q[0]=r&BASE_MASK; q[1]=(r>>16)&BASE_MASK; q[2]=(r>>32)&BASE_MASK; q[3]=(r>>48)&BASE_MASK;
}
static void print_result(const Result &r) {
  unsigned x[4],y[4];
  // Packed order is lexicographic in (largest,...,smallest). Results are stored
  // smaller first, but conventionally printed with the larger quadruple left.
  unpack(r.right,x); unpack(r.left,y);
  printf("%u^7 + %u^7 + %u^7 + %u^7 = %u^7 + %u^7 + %u^7 + %u^7\n",
         x[3],x[2],x[1],x[0],y[3],y[2],y[1],y[0]);
}
static void usage(const char *p) {
  fprintf(stderr,
    "Usage: %s [R] [--radius-low L] [--partition-bits P] [--partition-first I] [--partition-last J]\n"
    "             [--table-gib G] [--hit-cap N]\n"
    "Searches L^7 <= a^7+b^7+c^7+d^7 < R^7. With no R, continues indefinitely.\n"
    "All reported equalities are exact.\n", p);
  exit(1);
}

static int search_stage_main(int argc, char **argv) {
  if (argc<2) usage(argv[0]);
  int radius=atoi(argv[1]), radius_low=0, B=radius+1;
  unsigned bits=0; uint64_t first=0,last=UINT64_MAX;
  double table_gib=0;
#ifdef CHEAP_FINGERPRINT
  uint64_t hit_cap=1000000;
#else
  uint64_t hit_cap=10000000;
#endif
  for(int i=2;i<argc;i++) {
    auto val=[&](){ if(++i>=argc) usage(argv[0]); return argv[i]; };
    if(!strcmp(argv[i],"--radius-low")) radius_low=atoi(val());
    else if(!strcmp(argv[i],"--partition-bits")) bits=atoi(val());
    else if(!strcmp(argv[i],"--partition-first")) first=strtoull(val(),0,0);
    else if(!strcmp(argv[i],"--partition-last")) last=strtoull(val(),0,0);
    else if(!strcmp(argv[i],"--table-gib")) table_gib=atof(val());
    else if(!strcmp(argv[i],"--hit-cap")) hit_cap=strtoull(val(),0,0);
    else usage(argv[0]);
  }
  if(radius<4 || radius>65534 || radius_low<0 || radius_low>=radius || bits>30) usage(argv[0]);
  int dev=0; cudaDeviceProp prop{}; CUDA_OK(cudaGetDeviceProperties(&prop,dev));
  CUDA_OK(cudaSetDevice(dev));
  size_t free_b,total_b; CUDA_OK(cudaMemGetInfo(&free_b,&total_b));
  if(table_gib<=0) table_gib=(free_b/(double)(1ULL<<30))*0.68;
  uint64_t target_slots=(uint64_t)(table_gib*(1ULL<<30)/16.0), slots=1;
  long double n=(long double)B*(B-1)*(B-2)*(B-3)/24.0L;
  uint64_t useful=1;
  while ((long double)useful*0.62L<n && useful<(1ULL<<62)) useful<<=1;
  target_slots=std::min(target_slots,useful);
  while((slots<<1)<=target_slots) slots<<=1;
  if(!bits) { while(n/(1ULL<<bits) > slots*0.45L) ++bits; }
  uint64_t parts=1ULL<<bits; if(last==UINT64_MAX || last>=parts) last=parts-1;
  if(first>last) usage(argv[0]);
  fprintf(stderr,"GPU: %s, VRAM free %.1f GiB; radius shell [%d^7, %d^7), bases 0..%d\n",
          prop.name,free_b/(double)(1ULL<<30),radius_low,radius,radius);
  fprintf(stderr,"GPU buffers: %" PRIu64 " slots (%.2f GiB); planned quantile buckets=%" PRIu64
                 ", requested [%" PRIu64 ",%" PRIu64 "]\n",
          slots,slots*16.0/(1ULL<<30),parts,first,last);

  std::vector<Pair> hp; hp.reserve((uint64_t)B*(B-1)/2);
  for(int b=1;b<B;b++) for(int a=0;a<b;a++) {
    unsigned __int128 s=pow7(a)+pow7(b);
    hp.push_back({(uint64_t)s,(uint32_t)(s>>64),(uint16_t)a,(uint16_t)b});
  }
  std::sort(hp.begin(),hp.end(),[](const Pair&a,const Pair&b){
    return phi(a)!=phi(b)?phi(a)<phi(b):a.lo<b.lo;
  });
  Pair *dp; uint32_t *valid=nullptr; SortKey *keys,*sorted_keys; SortValue *values,*sorted_values;
  int *pair_index=nullptr,index_shift=0,index_bits=0;
  uint64_t *raw_reps=nullptr,*dp7lo; uint32_t *dp7hi,*duplicate_bits=nullptr; Hit *dh;
  unsigned long long *dc,*ds,*df;
  CUDA_OK(cudaMalloc(&dp,hp.size()*sizeof(Pair)));
  CUDA_OK(cudaMemcpy(dp,hp.data(),hp.size()*sizeof(Pair),cudaMemcpyHostToDevice));
#ifdef CHEAP_FINGERPRINT
  index_bits=20;
  unsigned __int128 pair_max=pow7(B-1)+pow7(B-2); int width=0;
  for(auto x=pair_max;x;x>>=1) ++width;
  index_shift=std::max(0,width-index_bits);
  uint32_t index_bins=1u<<index_bits;
  std::vector<int> hindex(index_bins+1); size_t ip=0;
  for(uint32_t z=0;z<=index_bins;z++) {
    while(ip<hp.size() && sum_bin(hp[ip].lo,hp[ip].hi,index_shift)<z) ++ip;
    hindex[z]=(int)ip;
  }
  CUDA_OK(cudaMalloc(&pair_index,hindex.size()*sizeof(int)));
  CUDA_OK(cudaMemcpy(pair_index,hindex.data(),hindex.size()*sizeof(int),cudaMemcpyHostToDevice));
#endif
  int valid_words=0,band_width=1,active_bands=0;
#ifdef LARGE_B_OPT
#ifdef CHEAP_FINGERPRINT
  // A 64-band bitmap alone costs 1.6 GiB at radius 20,000. Sixteen bands
  // retain useful c>b rejection while leaving enough VRAM for radix buffers.
  active_bands=(B>=9000)?16:VALID_BANDS;
#else
  active_bands=(B>=9000)?16:VALID_BANDS;
#endif
  valid_words=((int)hp.size()+31)/32; band_width=(B+active_bands-1)/active_bands;
  CUDA_OK(cudaMalloc(&valid,(uint64_t)active_bands*valid_words*4));
  build_band_bits<<<4096,256>>>(dp,(int)hp.size(),valid,valid_words,band_width,active_bands);
  CUDA_OK(cudaGetLastError()); CUDA_OK(cudaDeviceSynchronize());
#endif
  std::vector<uint64_t> hp7lo(B); std::vector<uint32_t> hp7hi(B);
  for(int i=0;i<B;i++){auto x=pow7(i);hp7lo[i]=(uint64_t)x;hp7hi[i]=(uint32_t)(x>>64);}
  CUDA_OK(cudaMalloc(&dp7lo,B*8)); CUDA_OK(cudaMalloc(&dp7hi,B*4));
  CUDA_OK(cudaMemcpy(dp7lo,hp7lo.data(),B*8,cudaMemcpyHostToDevice));
  CUDA_OK(cudaMemcpy(dp7hi,hp7hi.data(),B*4,cudaMemcpyHostToDevice));
  // The old unrestricted random-four-base sampler underestimates the tails of
  // canonical a<b<c<d sums.  Keep the largest buffer that fits the target GPU;
  // interval count controls work, while undersizing this buffer only creates
  // false incomplete runs.
#ifdef LARGE_B_OPT
  uint64_t capacity=(B>=9000)?120000000ULL:((B>=5000)?160000000ULL:120000000ULL);
#else
  uint64_t capacity=(B>=1000)?120000000ULL:(uint64_t)std::max<long double>(1000000.0L,n/parts*2.5L);
#endif
  size_t free_now=0,total_now=0; CUDA_OK(cudaMemGetInfo(&free_now,&total_now));
  double alloc_gib=std::min(table_gib,std::max(0.0,(free_now/(double)(1ULL<<30))-0.20));
  // Respect the actual memory budget. In the optimized layout each candidate
  // needs 24 bytes in persistent radix buffers, plus CUB scratch space. The
  // conservative divisor also leaves room for pairs, indices, and collisions.
#ifdef LARGE_B_OPT
  capacity=std::min(capacity,(uint64_t)(alloc_gib*(1ULL<<30)/32.0));
#else
  capacity=std::min(capacity,(uint64_t)(alloc_gib*(1ULL<<30)/40.0));
#endif
  capacity=std::max<uint64_t>(capacity,1000000);
  uint64_t duplicate_capacity=capacity;
#ifdef LARGE_B_OPT
  duplicate_capacity=std::min<uint64_t>(capacity,std::max<uint64_t>(4000000,capacity/8));
#endif
  CUDA_OK(cudaMalloc(&keys,capacity*sizeof(SortKey)));
  CUDA_OK(cudaMalloc(&sorted_keys,capacity*sizeof(SortKey)));
  CUDA_OK(cudaMalloc(&values,duplicate_capacity*sizeof(SortValue)));
  CUDA_OK(cudaMalloc(&sorted_values,duplicate_capacity*sizeof(SortValue)));
#ifdef LARGE_B_OPT
  CUDA_OK(cudaMalloc(&raw_reps,capacity*8));
  CUDA_OK(cudaMalloc(&duplicate_bits,2ULL*BLOOM_WORDS*4));
#endif
  CUDA_OK(cudaMalloc(&dh,hit_cap*sizeof(Hit)));
  CUDA_OK(cudaMalloc(&dc,8)); CUDA_OK(cudaMalloc(&ds,8)); CUDA_OK(cudaMalloc(&df,8));
  size_t temp_bytes=0;
  constexpr int RADIX_BITS=32;
  cub::DeviceRadixSort::SortKeys(nullptr,temp_bytes,keys,sorted_keys,(uint32_t)capacity,0,RADIX_BITS);
  size_t pair_temp_bytes=0;
  cub::DeviceRadixSort::SortPairs(nullptr,pair_temp_bytes,keys,sorted_keys,values,sorted_values,(uint32_t)duplicate_capacity,0,RADIX_BITS);
  temp_bytes=std::max(temp_bytes,pair_temp_bytes);
  void *temp=nullptr; CUDA_OK(cudaMalloc(&temp,temp_bytes));
  std::unordered_set<std::string> printed;
  std::vector<Result> results;
  bool incomplete=false;
  std::vector<unsigned __int128> bounds(parts+1);
  unsigned __int128 minimum=pow7(radius_low), maximum=pow7(radius);
  bounds[0]=minimum; bounds[parts]=maximum;
#ifdef LARGE_B_OPT
  size_t sample_count=std::min<uint64_t>(2000000ULL,std::max<uint64_t>(250000ULL,parts*16));
#else
  size_t sample_count=1000000;
#endif
  std::vector<double> sample; sample.reserve(sample_count);
  std::mt19937_64 rng(0x744744ULL);
  std::uniform_int_distribution<unsigned> pick(0,B-1);
  long double scale=(long double)(maximum-minimum);
  while(sample.size()<sample_count) {
    unsigned __int128 s=0;
    unsigned q[4];
    do { for(int k=0;k<4;k++) q[k]=pick(rng); std::sort(q,q+4); }
    while(q[0]==q[1] || q[1]==q[2] || q[2]==q[3]);
    for(int k=0;k<4;k++) s+=pow7(q[k]);
    if(s<minimum || s>=maximum) continue;
    sample.push_back((double)((long double)(s-minimum)/scale));
  }
  std::sort(sample.begin(),sample.end());
  for(uint64_t k=1;k<parts;k++)
    bounds[k]=minimum+(unsigned __int128)(scale*sample[(size_t)(((__uint128_t)k*sample.size())/parts)]);
  std::deque<std::pair<unsigned __int128,unsigned __int128>> work;
  for(uint64_t p=first;p<=last;p++) {
    if(bounds[p]<bounds[p+1]) work.emplace_back(bounds[p],bounds[p+1]);
    if(p==UINT64_MAX) break;
  }
  uint64_t job=0,splits=0;
  unsigned __int128 proven_sum=minimum;
  auto last_progress=std::chrono::steady_clock::now();
  fprintf(stderr,"Search queue: %zu non-empty exact-sum intervals. Oversized intervals split automatically.\n",
          work.size());
  while(!work.empty()) {
    auto interval=work.front(); work.pop_front();
    unsigned __int128 rb=interval.first,re=interval.second;
    CUDA_OK(cudaMemset(dc,0,8));
    CUDA_OK(cudaMemset(ds,0,8)); CUDA_OK(cudaMemset(df,0,8));
#ifdef MERGED_BOUNDS
    generate_merged<<<4096,256>>>(dp,(int)hp.size(),valid,valid_words,band_width,(uint64_t)rb,(uint32_t)(rb>>64),
                           (uint64_t)re,(uint32_t)(re>>64),keys,values,raw_reps,capacity,dc,df);
#else
    generate<<<4096,256>>>(dp,(int)hp.size(),valid,valid_words,band_width,pair_index,index_shift,index_bits,(uint64_t)rb,(uint32_t)(rb>>64),
                           (uint64_t)re,(uint32_t)(re>>64),
                           keys,values,raw_reps,capacity,nullptr,nullptr,0,dc,ds,df);
#endif
    CUDA_OK(cudaGetLastError()); CUDA_OK(cudaDeviceSynchronize());
    unsigned long long count,selected,full;
    CUDA_OK(cudaMemcpy(&count,dc,8,cudaMemcpyDeviceToHost));
    CUDA_OK(cudaMemcpy(&selected,ds,8,cudaMemcpyDeviceToHost));
    CUDA_OK(cudaMemcpy(&full,df,8,cudaMemcpyDeviceToHost));
    if(full || count>capacity) {
      unsigned __int128 mid=rb+(re-rb)/2;
      if(mid==rb || mid==re) {
        fprintf(stderr,"FATAL: indivisible exact interval exceeds output capacity\n"); return 4;
      }
      work.emplace_front(mid,re); work.emplace_front(rb,mid); ++splits;
      continue;
    }
#ifdef LARGE_B_OPT
    cub::DeviceRadixSort::SortKeys(temp,temp_bytes,keys,sorted_keys,(uint32_t)count,0,RADIX_BITS);
    CUDA_OK(cudaMemset(duplicate_bits,0,2ULL*BLOOM_WORDS*4));
    mark_duplicate_keys<<<4096,256>>>(sorted_keys,count,duplicate_bits);
    CUDA_OK(cudaMemset(dc,0,8)); CUDA_OK(cudaMemset(df,0,8));
    filter_duplicate_records<<<4096,256>>>(keys,count,duplicate_bits,sorted_keys,values,
                                           duplicate_capacity,dc,df);
    CUDA_OK(cudaGetLastError()); CUDA_OK(cudaDeviceSynchronize());
    unsigned long long duplicate_count,duplicate_full;
    CUDA_OK(cudaMemcpy(&duplicate_count,dc,8,cudaMemcpyDeviceToHost));
    CUDA_OK(cudaMemcpy(&duplicate_full,df,8,cudaMemcpyDeviceToHost));
    if(duplicate_full || duplicate_count>duplicate_capacity) {
      unsigned __int128 mid=rb+(re-rb)/2;
      if(mid==rb || mid==re) { fprintf(stderr,"FATAL: duplicate interval exceeds capacity\n"); return 4; }
      work.emplace_front(mid,re); work.emplace_front(rb,mid); ++splits; continue;
    }
    cub::DeviceRadixSort::SortPairs(temp,temp_bytes,sorted_keys,keys,values,sorted_values,(uint32_t)duplicate_count,0,RADIX_BITS);
    count=duplicate_count;
#else
    cub::DeviceRadixSort::SortPairs(temp,temp_bytes,keys,sorted_keys,values,sorted_values,(uint32_t)count,0,RADIX_BITS);
#endif
    CUDA_OK(cudaMemset(ds,0,8));
    scan_collisions<<<4096,256>>>(keys,sorted_values,raw_reps,count,dp7lo,dp7hi,dh,hit_cap,ds);
    CUDA_OK(cudaGetLastError()); CUDA_OK(cudaDeviceSynchronize());
    unsigned long long nhits;
    CUDA_OK(cudaMemcpy(&nhits,ds,8,cudaMemcpyDeviceToHost));
    if(nhits>hit_cap) { fprintf(stderr,"ERROR: collision buffer overflow; need %llu\n",nhits); return 4; }
    std::vector<Hit> hh(nhits);
    CUDA_OK(cudaMemcpy(hh.data(),dh,nhits*sizeof(Hit),cudaMemcpyDeviceToHost));
    // Group every representation seen for a fingerprint. This is necessary when
    // a random 64-bit collision was inserted before the two genuinely equal sums.
    std::unordered_map<uint64_t,std::vector<uint64_t>> groups;
    // Mixed 40-bit matches are deliberately cheap and somewhat frequent.
    // Reject them with exact arithmetic before allocating hash-map nodes.
    for(const auto &h:hh) {
      unsigned x[4],y[4]; unpack(h.first,x); unpack(h.second,y);
      unsigned __int128 sx=0,sy=0;
      for(int k=0;k<4;k++){sx+=pow7(x[k]);sy+=pow7(y[k]);}
      if(sx==sy) { auto &v=groups[h.fp]; v.push_back(h.first); v.push_back(h.second); }
    }
    for(auto &g:groups) {
      auto &v=g.second; std::sort(v.begin(),v.end()); v.erase(std::unique(v.begin(),v.end()),v.end());
      for(size_t i=0;i<v.size();i++) for(size_t j=i+1;j<v.size();j++) {
        unsigned x[4],y[4]; unpack(v[i],x); unpack(v[j],y);
        unsigned __int128 sx=0,sy=0; for(int k=0;k<4;k++){sx+=pow7(x[k]);sy+=pow7(y[k]);}
        if(sx!=sy) continue;
        unsigned common=0;
        for(int k=0;k<4;k++) {
          common=std::gcd(common,x[k]);
          common=std::gcd(common,y[k]);
        }
        if(common!=1) continue;
        uint64_t lo=std::min(v[i],v[j]), hi=std::max(v[i],v[j]);
        std::string key=u128(sx)+":"+std::to_string(lo)+":"+std::to_string(hi);
        if(!printed.insert(key).second) continue;
        results.push_back({sx,lo,hi});
        fprintf(stderr,"\n");
        printf("FOUND #%zu: ",results.size());
        print_result(results.back());
        fflush(stdout);
      }
    }
    if(full) {
      fprintf(stderr,
        "ERROR: table probe limit exceeded %llu times; candidates above were "
        "still checked, but this partition is incomplete. Increase partition "
        "bits or table size and rerun it.\n",full);
      incomplete=true;
      break;
    }
    proven_sum=re;
    auto now=std::chrono::steady_clock::now();
    double since=std::chrono::duration<double>(now-last_progress).count();
    if(since>=5.0 || work.empty()) {
      long double current=work.empty()?radius7(maximum):radius7(work.front().second);
      fprintf(stderr,"\rProven through radius %.6Lf | current radius %.6Lf      ",
              radius7(proven_sum),current);
      fflush(stderr); last_progress=now;
    }
    ++job;
  }
  bool exhaustive_partitions=(first==0 && last+1==parts);
  if(exhaustive_partitions)
    fprintf(stderr,"\nPROVEN: all solutions with sum < %d^7 have been listed (%" PRIu64
                   " intervals, %" PRIu64 " adaptive splits).\n",radius,job,splits);
  else
    fprintf(stderr,"\nPartition subset complete at current radius %d^7; no global proof boundary advanced.\n",radius);
  std::sort(results.begin(),results.end(),[](const Result &a,const Result &b) {
    unsigned ax[4],ay[4],bx[4],by[4];
    unpack(a.left,ax); unpack(a.right,ay); unpack(b.left,bx); unpack(b.right,by);
    unsigned am=std::max(ax[3],ay[3]), bm=std::max(bx[3],by[3]);
    if(am!=bm) return am>bm;
    if(a.sum!=b.sum) return a.sum>b.sum;
    if(a.left!=b.left) return a.left>b.left;
    return a.right>b.right;
  });
  printf("\nSummary (largest to smallest):\n");
  for(const auto &r:results) print_result(r);
  printf("Count: %zu%s\n",results.size(),incomplete?" (partial; search incomplete)":"");
  cudaFree(dp);if(valid)cudaFree(valid);if(pair_index)cudaFree(pair_index);cudaFree(dp7lo);cudaFree(dp7hi);cudaFree(keys);cudaFree(values);cudaFree(sorted_keys);cudaFree(sorted_values);
  if(raw_reps) cudaFree(raw_reps);
  if(duplicate_bits) cudaFree(duplicate_bits);
  cudaFree(dh);cudaFree(temp);cudaFree(dc);cudaFree(ds);cudaFree(df);
  return incomplete ? 3 : 0;
}

int main(int argc, char **argv) {
  int ceiling=0, option_start=1, start_radius=0;
  if(argc>1 && argv[1][0]!='-') {
    ceiling=atoi(argv[1]); option_start=2;
    if(ceiling<4 || ceiling>65534) usage(argv[0]);
  }
  std::vector<std::string> forwarded;
  for(int i=option_start;i<argc;i++) {
    if(!strcmp(argv[i],"--start-radius") || !strcmp(argv[i],"--radius-low")) {
      if(++i>=argc) usage(argv[0]); start_radius=atoi(argv[i]);
    } else forwarded.emplace_back(argv[i]);
  }
  if(start_radius<0 || (ceiling && start_radius>=ceiling)) usage(argv[0]);
  int proven=start_radius;
  int current=start_radius ? (ceiling?ceiling:std::min(65534,std::max(start_radius+1,(int)std::ceil(start_radius*1.25))))
                           : (ceiling ? std::min(ceiling,64) : 64);
  for(;;) {
    std::vector<std::string> storage;
    storage.emplace_back(argv[0]);
    storage.emplace_back(std::to_string(current));
    storage.emplace_back("--radius-low");
    storage.emplace_back(std::to_string(proven));
    for(const auto &s:forwarded) storage.emplace_back(s);
    std::vector<char*> stage_argv;
    for(auto &s:storage) stage_argv.push_back(s.data());
    int rc=search_stage_main((int)stage_argv.size(),stage_argv.data());
    if(rc) return rc;
    proven=current;
    if(ceiling && proven>=ceiling) return 0;
    if(proven==65534) {
      fprintf(stderr,"Representation limit reached at radius 65534; restart with a wider base representation.\n");
      return 5;
    }
    current=std::min(65534,std::max(proven+1,(int)std::ceil(proven*1.25)));
    if(ceiling) current=std::min(current,ceiling);
  }
}
