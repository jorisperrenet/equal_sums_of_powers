// Search for four eighth powers equal to three eighth powers plus a fourth power.
#define EIGHTH_LARGE_META
#define EIGHTH_V3_NO_MAIN
#define EIGHTH_V2_NO_MAIN
#define EIGHTH_NO_MAIN
#include <cuda_runtime.h>
#include <thrust/device_vector.h>
#include <thrust/host_vector.h>
#include <cub/device/device_radix_sort.cuh>
#include <cuda/std/tuple>

#include <algorithm>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <string>
#include <numeric>
#include <sstream>
#include <unordered_set>
#include <utility>
#include <vector>
#include <unistd.h>

#define CUDA_OK(x) do { cudaError_t e=(x); if(e!=cudaSuccess){ \
  std::fprintf(stderr,"%s:%d: %s\n",__FILE__,__LINE__,cudaGetErrorString(e)); \
  std::exit(2); }} while(0)

struct U128 { uint64_t lo, hi; };
struct Entry {
  U128 value;
  uint64_t meta;
};
#ifdef EIGHTH_LARGE_META
__host__ __device__ static inline uint64_t pack_meta(uint32_t a,uint32_t b,
                                                     uint32_t c,uint32_t h) {
  return (uint64_t)h|((uint64_t)a<<21)|((uint64_t)b<<32)|((uint64_t)c<<43);
}
__host__ __device__ static inline uint32_t eh(const Entry &e) {
  return (uint32_t)(e.meta&((1u<<21)-1));
}
__host__ __device__ static inline uint32_t ea(const Entry &e) {
  return (uint32_t)((e.meta>>21)&2047);
}
__host__ __device__ static inline uint32_t eb(const Entry &e) {
  return (uint32_t)((e.meta>>32)&2047);
}
__host__ __device__ static inline uint32_t ec(const Entry &e) {
  return (uint32_t)((e.meta>>43)&2047);
}
#else
__host__ __device__ static inline uint64_t pack_meta(uint32_t a,uint32_t b,
                                                     uint32_t c,uint32_t h) {
  return (uint64_t)h|((uint64_t)a<<20)|((uint64_t)b<<30)|((uint64_t)c<<40);
}
__host__ __device__ static inline uint32_t eh(const Entry &e) {
  return (uint32_t)(e.meta&((1u<<20)-1));
}
__host__ __device__ static inline uint32_t ea(const Entry &e) {
  return (uint32_t)((e.meta>>20)&1023);
}
__host__ __device__ static inline uint32_t eb(const Entry &e) {
  return (uint32_t)((e.meta>>30)&1023);
}
__host__ __device__ static inline uint32_t ec(const Entry &e) {
  return (uint32_t)((e.meta>>40)&1023);
}
#endif

__host__ __device__ static inline bool lt(U128 x, U128 y) {
  return x.hi < y.hi || (x.hi == y.hi && x.lo < y.lo);
}
__host__ __device__ static inline bool eq(U128 x, U128 y) {
  return x.hi == y.hi && x.lo == y.lo;
}
__host__ __device__ static inline U128 add(U128 x, U128 y) {
  U128 z{ x.lo + y.lo, x.hi + y.hi };
  z.hi += z.lo < x.lo;
  return z;
}
__host__ __device__ static inline U128 mul64(uint64_t x, uint64_t y) {
#ifdef __CUDA_ARCH__
  return U128{x*y, __umul64hi(x,y)};
#else
  unsigned __int128 z=(unsigned __int128)x*y;
  return U128{(uint64_t)z,(uint64_t)(z>>64)};
#endif
}
__host__ __device__ static inline U128 fourth(uint64_t x) {
  uint64_t x2=x*x;
  return mul64(x2,x2);
}
__host__ __device__ static inline U128 eighth(uint64_t x) {
  uint64_t x2=x*x, x4=x2*x2;
  return mul64(x4,x4);
}
static constexpr uint32_t BLOOM_WORD_BITS=24; // 64 MiB
static constexpr uint64_t BLOOM_BITS=1ull<<(BLOOM_WORD_BITS+5);
__host__ __device__ static inline uint64_t mix64(uint64_t x) {
  x^=x>>30; x*=0xbf58476d1ce4e5b9ULL;
  x^=x>>27; x*=0x94d049bb133111ebULL;
  return x^(x>>31);
}
__device__ static inline void bloom_add(uint32_t *b,U128 x) {
  uint64_t h1=mix64(x.lo^mix64(x.hi));
  uint64_t h2=mix64(x.hi^0x9e3779b97f4a7c15ULL^mix64(x.lo));
  atomicOr(&b[(h1&(BLOOM_BITS-1))>>5],1u<<(h1&31));
  atomicOr(&b[(h2&(BLOOM_BITS-1))>>5],1u<<(h2&31));
}
__device__ static inline bool bloom_has(const uint32_t *b,U128 x) {
  uint64_t h1=mix64(x.lo^mix64(x.hi));
  uint64_t h2=mix64(x.hi^0x9e3779b97f4a7c15ULL^mix64(x.lo));
  return (b[(h1&(BLOOM_BITS-1))>>5]&(1u<<(h1&31))) &&
         (b[(h2&(BLOOM_BITS-1))>>5]&(1u<<(h2&31)));
}

__global__ void build_square_bloom(uint32_t R,U128 low,U128 high,uint32_t *bloom) {
  uint64_t cube=(uint64_t)R*R*R;
  for(uint64_t rank=(uint64_t)blockIdx.x*blockDim.x+threadIdx.x;
      rank<cube;rank+=(uint64_t)gridDim.x*blockDim.x) {
    uint32_t a=(uint32_t)(rank/((uint64_t)R*R))+1;
    uint32_t b=(uint32_t)((rank/R)%R)+1;
    uint32_t c=(uint32_t)(rank%R)+1;
    if(a>b || b>c) continue;
    U128 base=add(add(eighth(a),eighth(b)),eighth(c));
    for(uint32_t d=1;d<R;d++) {
      U128 value=add(base,eighth(d));
      if(!lt(value,low) && lt(value,high)) bloom_add(bloom,value);
    }
  }
}

// Count or emit the points whose exact value lies in [low,high). One thread
// owns one canonical triple and finds its h interval by binary search.
__global__ void range_points(uint32_t R, U128 low, U128 high, Entry *out,
                             unsigned long long *used, bool emit,
                             const uint32_t *bloom,
                             unsigned long long capacity=~0ull) {
  uint64_t cube=(uint64_t)R*R*R;
  for (uint64_t rank=(uint64_t)blockIdx.x*blockDim.x+threadIdx.x;
       rank<cube; rank+=(uint64_t)gridDim.x*blockDim.x) {
    // Rectangular indexing spends a few cheap threads on rejected orderings,
    // but avoids the former O(R) combination-unranking loop.
    uint32_t a=(uint32_t)(rank/((uint64_t)R*R))+1;
    uint32_t b=(uint32_t)((rank/R)%R)+1;
    uint32_t c=(uint32_t)(rank%R)+1;
    if(a>b || b>c) continue;
    U128 base=add(add(eighth(a),eighth(b)),eighth(c));
    if(!lt(base,high)) continue;
    uint64_t hcap=(uint64_t)R*R;
    uint64_t l=1, r=hcap+1;
    while(l<r) {
      uint64_t m=l+(r-l)/2;
      if(!lt(add(base,fourth(m)),low)) r=m; else l=m+1;
    }
    uint64_t first=l;
    l=first; r=hcap+1;
    while(l<r) {
      uint64_t m=l+(r-l)/2;
      if(!lt(add(base,fourth(m)),high)) r=m; else l=m+1;
    }
    uint64_t count=l-first;
    if(!count) continue;
    if(bloom) {
      uint64_t matches=0;
      for(uint64_t n=0;n<count;n++)
        matches+=bloom_has(bloom,add(base,fourth(first+n)));
      if(!matches) continue;
      unsigned long long pos=atomicAdd(used,(unsigned long long)matches);
      if(!emit) continue;
      uint64_t put=0;
      for(uint64_t n=0;n<count;n++) {
        uint64_t h=first+n;
        Entry e{add(base,fourth(h)),pack_meta(a,b,c,(uint32_t)h)};
        if(bloom_has(bloom,e.value)) {
          if(pos+put<capacity) out[pos+put]=e;
          put++;
        }
      }
      continue;
    }
    unsigned long long pos=atomicAdd(used,(unsigned long long)count);
    if(!emit) continue;
    for(uint64_t n=0;n<count;n++) {
      uint64_t h=first+n;
      Entry e;
      e.value=add(base,fourth(h));
      e.meta=pack_meta(a,b,c,(uint32_t)h);
      if(pos+n<capacity) out[pos+n]=e;
    }
  }
}

struct EntryLess {
  __host__ __device__ bool operator()(Entry const& x, Entry const& y) const {
    return lt(x.value,y.value);
  }
};
struct EntryDecomposer {
  __host__ __device__ auto operator()(Entry &e) const {
    return ::cuda::std::tie(e.value.hi,e.value.lo);
  }
};

static unsigned __int128 host8(uint64_t x) {
  unsigned __int128 x2=(unsigned __int128)x*x, x4=x2*x2;
  return x4*x4;
}
static void fprint128(FILE *stream,U128 x) {
  unsigned __int128 v=((unsigned __int128)x.hi<<64)|x.lo;
  char buf[50]; int n=0;
  do { buf[n++]=char('0'+v%10); v/=10; } while(v);
  while(n--) std::fputc(buf[n],stream);
}
static uint32_t square_root_exact(uint32_t x) {
  uint32_t lo=0,hi=1000;
  while(lo<=hi) {
    uint32_t m=lo+(hi-lo)/2, q=m*m;
    if(q==x) return m;
    if(q<x) lo=m+1; else {
      if(m==0) break;
      hi=m-1;
    }
  }
  return 0;
}
static void print_solution(FILE *stream,const Entry &u,const Entry &v,
                           const char *suffix="") {
  std::fprintf(stream,"%u^8 + %u^8 + %u^8 + %u^4 = "
                      "%u^8 + %u^8 + %u^8 + %u^4  [sum=",
    ea(u),eb(u),ec(u),eh(u),ea(v),eb(v),ec(v),eh(v));
  fprint128(stream,u.value);
  std::fprintf(stream,"]%s\n",suffix);
}
static bool primitive_solution(const Entry &u,const Entry &v) {
  uint32_t g=0;
  const uint32_t bases[6]={ea(u),eb(u),ec(u),ea(v),eb(v),ec(v)};
  for(uint32_t x:bases) g=std::gcd(g,x);
  for(uint32_t p=2;(uint64_t)p*p<=g;p++) if(g%p==0) {
    uint64_t p2=(uint64_t)p*p;
    if(eh(u)%p2==0 && eh(v)%p2==0) return false;
    while(g%p==0) g/=p;
  }
  if(g>1) {
    uint64_t p2=(uint64_t)g*g;
    if(eh(u)%p2==0 && eh(v)%p2==0) return false;
  }
  return true;
}
static std::string canonical_qualified(const Entry &u,const Entry &v,
                                       uint32_t hs,uint32_t ks) {
  std::vector<uint32_t> l={ea(u),eb(u),ec(u)},r={ea(v),eb(v),ec(v)};
  std::ostringstream s;
  if(hs && !ks) {
    l.push_back(hs); std::sort(l.begin(),l.end()); std::sort(r.begin(),r.end());
    s<<"7|"; for(auto x:l)s<<x<<','; s<<"="; for(auto x:r)s<<x<<',';
    s<<"F"<<eh(v);
  } else if(ks && !hs) {
    r.push_back(ks); std::sort(r.begin(),r.end()); std::sort(l.begin(),l.end());
    s<<"7|"; for(auto x:r)s<<x<<','; s<<"="; for(auto x:l)s<<x<<',';
    s<<"F"<<eh(u);
  } else {
    l.push_back(hs); r.push_back(ks);
    std::sort(l.begin(),l.end()); std::sort(r.begin(),r.end());
    if(r<l) std::swap(l,r);
    s<<"8|"; for(auto x:l)s<<x<<','; s<<"="; for(auto x:r)s<<x<<',';
  }
  return s.str();
}

#ifndef EIGHTH_NO_MAIN
int main(int argc,char **argv) {
  uint32_t R=argc>1?(uint32_t)std::strtoul(argv[1],nullptr,10):30;
  bool disjoint=true;
  const char *square_path=nullptr;
  for(int arg=2;arg<argc;arg++) {
    if(std::string(argv[arg])=="--all") disjoint=false;
    else if(std::string(argv[arg])=="--square-report" && arg+1<argc)
      square_path=argv[++arg];
    else {
      std::fprintf(stderr,
        "usage: %s radius_integer(2..1000) [--all] [--square-report FILE]\n",
        argv[0]);
      return 2;
    }
  }
  if(R<2 || R>1000) {
    std::fprintf(stderr,
      "usage: %s radius_integer(2..1000) [--all] [--square-report FILE]\n",
      argv[0]);
    return 2;
  }
  cudaDeviceProp p{}; CUDA_OK(cudaGetDeviceProperties(&p,0));
  size_t free_b=0,total_b=0; CUDA_OK(cudaMemGetInfo(&free_b,&total_b));
  long double upper=(long double)R*(R+1)*(R+2)/6.0L*R*R;
  long double bytes=upper*sizeof(Entry);
  std::fprintf(stderr,
    "GPU: %s; R=%u; rectangular upper bound %.0Lf points (%.3Lf TiB)\n",
    p.name,R,upper,bytes/(1ULL<<40));
  unsigned __int128 lim=host8(R);
  uint64_t cube=(uint64_t)R*R*R;
  int blocks=(int)std::min<uint64_t>((cube+255)/256,65535);
  FILE *square_file=nullptr;
  if(square_path) {
    square_file=std::fopen(square_path,"w");
    if(!square_file) {
      std::perror(square_path);
      return 2;
    }
  }
  uint64_t groups=0,seven=0,eight=0,nonprimitive=0,duplicates=0;
  std::unordered_set<std::string> seen_qualified;
  uint32_t *bloom_d=nullptr;
  CUDA_OK(cudaMalloc(&bloom_d,(1ull<<BLOOM_WORD_BITS)*sizeof(uint32_t)));
  CUDA_OK(cudaMemGetInfo(&free_b,&total_b));

  // Recursively split exact value ranges until records plus sort workspace fit.
  uint32_t initial_parts=R>=150?16:1;
  std::vector<std::pair<unsigned __int128,unsigned __int128>> pending;
  for(uint32_t part=initial_parts;part>0;part--) {
    unsigned __int128 low=lim*(part-1)/initial_parts;
    unsigned __int128 high=lim*part/initial_parts;
    pending.emplace_back(low,high);
  }
  uint64_t partitions=0,total_points=0;
  const unsigned long long record_cap=48000000ull;
  while(!pending.empty()) {
    auto bounds=pending.back(); pending.pop_back();
    U128 low{(uint64_t)bounds.first,(uint64_t)(bounds.first>>64)};
    U128 high{(uint64_t)bounds.second,(uint64_t)(bounds.second>>64)};
    CUDA_OK(cudaMemset(bloom_d,0,(1ull<<BLOOM_WORD_BITS)*sizeof(uint32_t)));
    build_square_bloom<<<blocks,256>>>(R,low,high,bloom_d);
    CUDA_OK(cudaGetLastError()); CUDA_OK(cudaDeviceSynchronize());
    unsigned long long *used_d=nullptr;
    thrust::device_vector<Entry> d((size_t)record_cap);
    CUDA_OK(cudaMalloc(&used_d,sizeof(*used_d)));
    CUDA_OK(cudaMemset(used_d,0,sizeof(*used_d)));
    range_points<<<blocks,256>>>(R,low,high,
      thrust::raw_pointer_cast(d.data()),used_d,true,bloom_d,record_cap);
    CUDA_OK(cudaGetLastError()); CUDA_OK(cudaDeviceSynchronize());
    unsigned long long used=0;
    CUDA_OK(cudaMemcpy(&used,used_d,sizeof(used),cudaMemcpyDeviceToHost));
    CUDA_OK(cudaFree(used_d));
    if(used>record_cap) {
      d.clear(); d.shrink_to_fit();
      unsigned __int128 mid=bounds.first+(bounds.second-bounds.first)/2;
      if(mid==bounds.first) {
        std::fprintf(stderr,"A single value range exceeds the record buffer.\n");
        return 3;
      }
      pending.emplace_back(mid,bounds.second);
      pending.emplace_back(bounds.first,mid);
      continue;
    }
    d.resize((size_t)used);
    size_t radix_temp=0;
    CUDA_OK(cub::DeviceRadixSort::SortKeys(nullptr,radix_temp,
      (const Entry*)nullptr,(Entry*)nullptr,used,EntryDecomposer{},0,128));
    partitions++; total_points+=used;
    std::fprintf(stderr,"partition %" PRIu64 ": %llu retained points; sorting...\n",
                 partitions,used);
    thrust::device_vector<Entry> sorted((size_t)used);
    void *radix_storage=nullptr;
    CUDA_OK(cudaMalloc(&radix_storage,radix_temp));
    CUDA_OK(cub::DeviceRadixSort::SortKeys(radix_storage,radix_temp,
      thrust::raw_pointer_cast(d.data()),thrust::raw_pointer_cast(sorted.data()),
      used,EntryDecomposer{},0,128));
    CUDA_OK(cudaDeviceSynchronize());
    CUDA_OK(cudaFree(radix_storage));
    d.clear(); d.shrink_to_fit();
    thrust::host_vector<Entry> h=sorted;
    sorted.clear(); sorted.shrink_to_fit();
    for(size_t i=0;i<h.size();) {
      size_t j=i+1; while(j<h.size() && eq(h[i].value,h[j].value)) j++;
      if(j-i>1) {
        groups++;
        for(size_t x=i;x<j;x++) for(size_t y=x+1;y<j;y++) {
          const Entry &u=h[x],&v=h[y];
          if(disjoint) {
            const uint16_t left[3]={(uint16_t)ea(u),(uint16_t)eb(u),(uint16_t)ec(u)};
            const uint16_t right[3]={(uint16_t)ea(v),(uint16_t)eb(v),(uint16_t)ec(v)};
            bool shares=false;
            for(int l=0;l<3;l++) for(int r=0;r<3;r++)
              shares |= left[l]==right[r];
            if(shares) continue;
          }
          uint32_t hs=square_root_exact(eh(u)),ks=square_root_exact(eh(v));
          if(hs || ks) {
            if(!primitive_solution(u,v)) {
              nonprimitive++;
              continue;
            }
            std::string key=canonical_qualified(u,v,hs,ks);
            if(!seen_qualified.insert(key).second) {
              duplicates++;
              continue;
            }
            if(hs && ks) eight++; else seven++;
            char note[120];
            if(hs && ks)
              std::snprintf(note,sizeof(note),
                "  [8 EIGHTH POWERS: h=%u^2, k=%u^2]",hs,ks);
            else if(hs)
              std::snprintf(note,sizeof(note),
                "  [7 EIGHTH POWERS: h=%u^2]",hs);
            else
              std::snprintf(note,sizeof(note),
                "  [7 EIGHTH POWERS: k=%u^2]",ks);
            print_solution(stdout,u,v,note);
            std::fflush(stdout);
            if(square_file) {
              print_solution(square_file,u,v,note);
              std::fflush(square_file);
            }
          }
        }
      }
      i=j;
    }
  }
  CUDA_OK(cudaFree(bloom_d));
  std::fprintf(stderr,
    "partitions=%" PRIu64 "; points=%" PRIu64 "; collision groups=%" PRIu64
    "; primitive unique qualifying=%zu\n",
    partitions,total_points,groups,seen_qualified.size());
  if(square_file) std::fclose(square_file);
  const bool color=isatty(fileno(stderr));
  std::fprintf(stderr,
    "\n%s============================================================%s\n"
    "%s  IMPORTANT: SQUARE FOURTH-POWER BASE REPORT%s\n"
    "  Exactly 7 eighth-power terms : %" PRIu64 "\n"
    "  All 8 eighth-power terms     : %" PRIu64 "\n"
    "  Primitive unique cases        : %" PRIu64 "\n"
    "  Non-primitive cases removed   : %" PRIu64 "\n"
    "  Duplicate identities removed  : %" PRIu64 "\n",
    color?"\033[1;33m":"",color?"\033[0m":"",
    color?"\033[1;33m":"",color?"\033[0m":"",seven,eight,seven+eight,
    nonprimitive,duplicates);
  if(square_path) std::fprintf(stderr,"  Report file: %s\n",square_path);
  std::fprintf(stderr,
    "%s============================================================%s\n",
    color?"\033[1;33m":"",color?"\033[0m":"");
}
#endif

#include <cmath>

// Version 2: all value-partition Bloom filters are populated in one pass.
static constexpr uint32_t V2_PARTS=64;
static constexpr uint32_t V2_WORD_BITS=22; // 16 MiB per partition, 1 GiB total

__device__ static inline void v2_bloom_add(uint32_t *all,uint32_t part,U128 x) {
  uint64_t z=x.lo^(x.hi*0x9e3779b97f4a7c15ULL);
  uint64_t h1=z*0x9e3779b97f4a7c15ULL;
  uint64_t h2=(z^0xd1b54a32d192ed03ULL)*0x94d049bb133111ebULL;
  uint64_t bit1=h1>>(64-(V2_WORD_BITS+5));
  uint64_t bit2=h2>>(64-(V2_WORD_BITS+5));
  uint32_t *b=all+((uint64_t)part<<V2_WORD_BITS);
  atomicOr(&b[bit1>>5],1u<<(bit1&31));
  atomicOr(&b[bit2>>5],1u<<(bit2&31));
}
__device__ static inline bool v2_bloom_has(const uint32_t *b,U128 x) {
  uint64_t z=x.lo^(x.hi*0x9e3779b97f4a7c15ULL);
  uint64_t h1=z*0x9e3779b97f4a7c15ULL;
  uint64_t h2=(z^0xd1b54a32d192ed03ULL)*0x94d049bb133111ebULL;
  uint64_t bit1=h1>>(64-(V2_WORD_BITS+5));
  uint64_t bit2=h2>>(64-(V2_WORD_BITS+5));
  return (b[bit1>>5]&(1u<<(bit1&31))) &&
         (b[bit2>>5]&(1u<<(bit2&31)));
}

__global__ void v2_build_blooms(uint32_t R,const U128 *bounds,uint32_t *blooms) {
  uint64_t cube=(uint64_t)R*R*R;
  for(uint64_t rank=(uint64_t)blockIdx.x*blockDim.x+threadIdx.x;
      rank<cube;rank+=(uint64_t)gridDim.x*blockDim.x) {
    uint32_t a=(uint32_t)(rank/((uint64_t)R*R))+1;
    uint32_t b=(uint32_t)((rank/R)%R)+1;
    uint32_t c=(uint32_t)(rank%R)+1;
    if(a>b || b>c) continue;
    U128 base=add(add(eighth(a),eighth(b)),eighth(c));
    for(uint32_t d=1;d<R;d++) {
      U128 value=add(base,eighth(d));
      if(!lt(value,bounds[V2_PARTS])) continue;
      uint32_t lo=0,hi=V2_PARTS;
      while(lo+1<hi) {
        uint32_t m=(lo+hi)/2;
        if(lt(value,bounds[m])) hi=m; else lo=m;
      }
      v2_bloom_add(blooms,lo,value);
    }
  }
}

__global__ void v2_generate(uint32_t R,U128 low,U128 high,const uint32_t *bloom,
                            Entry *out,unsigned long long *used,
                            unsigned long long capacity) {
  uint64_t cube=(uint64_t)R*R*R;
  for(uint64_t rank=(uint64_t)blockIdx.x*blockDim.x+threadIdx.x;
      rank<cube;rank+=(uint64_t)gridDim.x*blockDim.x) {
    uint32_t a=(uint32_t)(rank/((uint64_t)R*R))+1;
    uint32_t b=(uint32_t)((rank/R)%R)+1;
    uint32_t c=(uint32_t)(rank%R)+1;
    if(a>b || b>c) continue;
    U128 base=add(add(eighth(a),eighth(b)),eighth(c));
    if(!lt(base,high)) continue;
    uint64_t cap=(uint64_t)R*R,l=1,r=cap+1;
    while(l<r) {
      uint64_t m=l+(r-l)/2;
      if(!lt(add(base,fourth(m)),low)) r=m; else l=m+1;
    }
    uint64_t first=l; r=cap+1;
    while(l<r) {
      uint64_t m=l+(r-l)/2;
      if(!lt(add(base,fourth(m)),high)) r=m; else l=m+1;
    }
    uint64_t last=l;
    for(uint64_t h=first;h<last;h++) {
      Entry e{add(base,fourth(h)),pack_meta(a,b,c,(uint32_t)h)};
      bool hit=v2_bloom_has(bloom,e.value);
      unsigned mask=__ballot_sync(__activemask(),hit);
      if(hit) {
        int leader=__ffs(mask)-1;
        unsigned long long pos=0;
        if((threadIdx.x&31)==leader)
          pos=atomicAdd(used,(unsigned long long)__popc(mask));
        pos=__shfl_sync(mask,pos,leader);
        unsigned lane=threadIdx.x&31;
        unsigned before=lane?__popc(mask&((1u<<lane)-1)):0;
        if(pos+before<capacity) out[pos+before]=e;
      }
    }
  }
}

#ifndef EIGHTH_V2_NO_MAIN
int main(int argc,char **argv) {
  uint32_t R=argc>1?(uint32_t)std::strtoul(argv[1],nullptr,10):200;
  if(R<2 || R>1000) {
    std::fprintf(stderr,"usage: %s radius_integer(2..1000)\n",argv[0]);
    return 2;
  }
  cudaDeviceProp prop{}; CUDA_OK(cudaGetDeviceProperties(&prop,0));
  unsigned __int128 lim=host8(R);
  std::vector<U128> hb(V2_PARTS+1);
  for(uint32_t i=0;i<=V2_PARTS;i++) {
    long double q=(long double)i/V2_PARTS;
    unsigned __int128 x=i==V2_PARTS?lim:
      (unsigned __int128)(std::pow(q,1.6L)*(long double)lim);
    hb[i]={(uint64_t)x,(uint64_t)(x>>64)};
  }
  U128 *bounds_d=nullptr;
  CUDA_OK(cudaMalloc(&bounds_d,hb.size()*sizeof(U128)));
  CUDA_OK(cudaMemcpy(bounds_d,hb.data(),hb.size()*sizeof(U128),cudaMemcpyHostToDevice));
  uint32_t *blooms_d=nullptr;
  size_t bloom_bytes=(size_t)V2_PARTS*(1ull<<V2_WORD_BITS)*sizeof(uint32_t);
  CUDA_OK(cudaMalloc(&blooms_d,bloom_bytes));
  CUDA_OK(cudaMemset(blooms_d,0,bloom_bytes));
  uint64_t cube=(uint64_t)R*R*R;
  int blocks=(int)std::min<uint64_t>((cube+255)/256,65535);
  std::fprintf(stderr,"v2 GPU: %s; R=%u; building %u Bloom partitions once...\n",
               prop.name,R,V2_PARTS);
  v2_build_blooms<<<blocks,256>>>(R,bounds_d,blooms_d);
  CUDA_OK(cudaGetLastError()); CUDA_OK(cudaDeviceSynchronize());

  const unsigned long long record_cap=42000000ull;
  uint64_t groups=0,seven=0,eight=0,nonprimitive=0,duplicates=0,total=0;
  std::unordered_set<std::string> seen;
  for(uint32_t part=0;part<V2_PARTS;part++) {
    thrust::device_vector<Entry> input((size_t)record_cap);
    unsigned long long *used_d=nullptr;
    CUDA_OK(cudaMalloc(&used_d,sizeof(*used_d)));
    CUDA_OK(cudaMemset(used_d,0,sizeof(*used_d)));
    const uint32_t *bloom=blooms_d+((uint64_t)part<<V2_WORD_BITS);
    v2_generate<<<blocks,256>>>(R,hb[part],hb[part+1],bloom,
      thrust::raw_pointer_cast(input.data()),used_d,record_cap);
    CUDA_OK(cudaGetLastError()); CUDA_OK(cudaDeviceSynchronize());
    unsigned long long used=0;
    CUDA_OK(cudaMemcpy(&used,used_d,sizeof(used),cudaMemcpyDeviceToHost));
    CUDA_OK(cudaFree(used_d));
    if(used>record_cap) {
      std::fprintf(stderr,"v2 partition %u overflow: %llu > %llu\n",
                   part+1,used,record_cap);
      return 3;
    }
    input.resize((size_t)used); total+=used;
    std::fprintf(stderr,"v2 partition %u/%u: %llu retained\n",
                 part+1,V2_PARTS,used);
    size_t temp_bytes=0;
    CUDA_OK(cub::DeviceRadixSort::SortKeys(nullptr,temp_bytes,
      (const Entry*)nullptr,(Entry*)nullptr,used,EntryDecomposer{},0,128));
    thrust::device_vector<Entry> sorted((size_t)used);
    void *temp=nullptr; CUDA_OK(cudaMalloc(&temp,temp_bytes));
    CUDA_OK(cub::DeviceRadixSort::SortKeys(temp,temp_bytes,
      thrust::raw_pointer_cast(input.data()),thrust::raw_pointer_cast(sorted.data()),
      used,EntryDecomposer{},0,128));
    CUDA_OK(cudaDeviceSynchronize()); CUDA_OK(cudaFree(temp));
    input.clear(); input.shrink_to_fit();
    thrust::host_vector<Entry> h=sorted;
    sorted.clear(); sorted.shrink_to_fit();
    for(size_t i=0;i<h.size();) {
      size_t j=i+1; while(j<h.size()&&eq(h[i].value,h[j].value))j++;
      if(j-i>1) {
        groups++;
        for(size_t x=i;x<j;x++) for(size_t y=x+1;y<j;y++) {
          const Entry &u=h[x],&v=h[y];
          const uint16_t L[3]={(uint16_t)ea(u),(uint16_t)eb(u),(uint16_t)ec(u)};
          const uint16_t Q[3]={(uint16_t)ea(v),(uint16_t)eb(v),(uint16_t)ec(v)};
          bool shares=false;
          for(int l=0;l<3;l++)for(int r=0;r<3;r++)shares|=L[l]==Q[r];
          if(shares)continue;
          uint32_t hs=square_root_exact(eh(u)),ks=square_root_exact(eh(v));
          if(!hs&&!ks)continue;
          if(!primitive_solution(u,v)){nonprimitive++;continue;}
          std::string key=canonical_qualified(u,v,hs,ks);
          if(!seen.insert(key).second){duplicates++;continue;}
          if(hs&&ks)eight++;else seven++;
          char note[120];
          if(hs&&ks)std::snprintf(note,sizeof(note),
            "  [8 EIGHTH POWERS: h=%u^2, k=%u^2]",hs,ks);
          else if(hs)std::snprintf(note,sizeof(note),
            "  [7 EIGHTH POWERS: h=%u^2]",hs);
          else std::snprintf(note,sizeof(note),
            "  [7 EIGHTH POWERS: k=%u^2]",ks);
          print_solution(stdout,u,v,note); std::fflush(stdout);
        }
      }
      i=j;
    }
  }
  CUDA_OK(cudaFree(blooms_d)); CUDA_OK(cudaFree(bounds_d));
  std::fprintf(stderr,
    "v2 points=%" PRIu64 "; groups=%" PRIu64 "; primitive unique=%zu; "
    "nonprimitive=%" PRIu64 "; duplicates=%" PRIu64 "\n",
    total,groups,seen.size(),nonprimitive,duplicates);
  std::fprintf(stderr,"v2 exactly7=%" PRIu64 "; all8=%" PRIu64 "\n",seven,eight);
}
#endif


struct Hit { Entry u,v; };

__global__ void v3_generate128(uint32_t R,U128 low,U128 high,
  const U128 *bounds,const uint32_t *blooms,
  const uint32_t *allowed_h,Entry *out,unsigned long long *used,
  unsigned long long capacity) {
  uint64_t square=(uint64_t)R*R;
  for(uint64_t rank=(uint64_t)blockIdx.x*blockDim.x+threadIdx.x;
      rank<square;rank+=(uint64_t)gridDim.x*blockDim.x) {
    uint32_t a=(uint32_t)(rank/R)+1;
    uint32_t b=(uint32_t)(rank%R)+1;
    if(a>b)continue;
    U128 ab=add(eighth(a),eighth(b));
    for(uint32_t c=b;c<=R;c++) {
      U128 base=add(ab,eighth(c));
      if(!lt(base,high))break;
      uint64_t hcap=(uint64_t)R*R,l=1,r=hcap+1;
      while(l<r) {
        uint64_t m=l+(r-l)/2;
        if(!lt(add(base,fourth(m)),low))r=m;else l=m+1;
      }
      uint64_t first=l;r=hcap+1;
      while(l<r) {
        uint64_t m=l+(r-l)/2;
        if(!lt(add(base,fourth(m)),high))r=m;else l=m+1;
      }
      uint32_t base_residue=(uint32_t)base.lo&4095u;
      uint64_t h=first;
      while(h<l) {
        uint32_t residue=(uint32_t)h&4095u;
        uint32_t word=residue>>5,offset=residue&31;
        uint32_t hmask=__ldg(&allowed_h[(uint64_t)base_residue*128+word]);
        hmask&=~0u<<offset;
        if(!hmask) { h+=32-offset; continue; }
        uint32_t bit=__ffs(hmask)-1;
        uint64_t candidate=(h&~31ull)+bit;
        if(candidate>=l)break;
        h=candidate;
        Entry e{add(base,fourth(h)),pack_meta(a,b,c,(uint32_t)h)};
        uint32_t lo=0,hi=V2_PARTS;
        while(lo+1<hi) {
          uint32_t m=(lo+hi)/2;
          if(lt(e.value,bounds[m]))hi=m;else lo=m;
        }
        const uint32_t *chosen=blooms+((uint64_t)lo<<V2_WORD_BITS);
        bool hit=v2_bloom_has(chosen,e.value);
        unsigned mask=__ballot_sync(__activemask(),hit);
        if(hit) {
          int leader=__ffs(mask)-1;
          unsigned long long pos=0;
          if((threadIdx.x&31)==leader)
            pos=atomicAdd(used,(unsigned long long)__popc(mask));
          pos=__shfl_sync(mask,pos,leader);
          unsigned lane=threadIdx.x&31;
          unsigned before=lane?__popc(mask&((1u<<lane)-1)):0;
          if(pos+before<capacity)out[pos+before]=e;
        }
        h++;
      }
    }
  }
}

__device__ static uint32_t d_square_root_exact(uint32_t x) {
  uint32_t lo=0,hi=1000;
  while(lo<=hi) {
    uint32_t m=lo+(hi-lo)/2,q=m*m;
    if(q==x)return m;
    if(q<x)lo=m+1;
    else { if(!m)break; hi=m-1; }
  }
  return 0;
}
__device__ static uint32_t d_gcd(uint32_t a,uint32_t b) {
  while(b){uint32_t t=a%b;a=b;b=t;} return a;
}
__device__ static bool d_primitive(const Entry &u,const Entry &v) {
  uint32_t vals[6]={ea(u),eb(u),ec(u),ea(v),eb(v),ec(v)},g=0;
  for(int i=0;i<6;i++)g=d_gcd(g,vals[i]);
  for(uint32_t p=2;(uint64_t)p*p<=g;p++)if(g%p==0) {
    uint64_t p2=(uint64_t)p*p;
    if(eh(u)%p2==0&&eh(v)%p2==0)return false;
    while(g%p==0)g/=p;
  }
  return g<=1||eh(u)%((uint64_t)g*g)||eh(v)%((uint64_t)g*g);
}

__global__ void filter_collision_runs(const Entry *a,uint64_t n,Hit *hits,
  unsigned long long hit_cap,unsigned long long *hit_count,
  unsigned long long *group_count,unsigned long long *nonprimitive) {
  for(uint64_t i=(uint64_t)blockIdx.x*blockDim.x+threadIdx.x;
      i<n;i+=(uint64_t)gridDim.x*blockDim.x) {
    if(i&&eq(a[i-1].value,a[i].value))continue;
    uint64_t j=i+1;
    while(j<n&&eq(a[i].value,a[j].value))j++;
    if(j==i+1)continue;
    atomicAdd(group_count,1ull);
    for(uint64_t x=i;x<j;x++)for(uint64_t y=x+1;y<j;y++) {
      const Entry &u=a[x],&v=a[y];
      uint32_t L[3]={ea(u),eb(u),ec(u)},R[3]={ea(v),eb(v),ec(v)};
      bool shares=false;
      #pragma unroll
      for(int l=0;l<3;l++)for(int r=0;r<3;r++)shares|=L[l]==R[r];
      if(shares)continue;
      uint32_t hs=d_square_root_exact(eh(u)),ks=d_square_root_exact(eh(v));
      if(!hs&&!ks)continue;
      if(!d_primitive(u,v)){atomicAdd(nonprimitive,1ull);continue;}
      unsigned long long pos=atomicAdd(hit_count,1ull);
      if(pos<hit_cap)hits[pos]={u,v};
    }
  }
}

#ifndef EIGHTH_V3_NO_MAIN
int main(int argc,char **argv) {
  uint32_t R=argc>1?(uint32_t)std::strtoul(argv[1],nullptr,10):200;
  if(R<2||R>1000){std::fprintf(stderr,"v3 supports radius 2..1000\n");return 2;}
  cudaDeviceProp prop{};CUDA_OK(cudaGetDeviceProperties(&prop,0));
  std::vector<uint8_t> eighth_residue(65536),cur(65536),next(65536);
  std::vector<uint32_t> base_residues;
  for(uint32_t x=1;x<=R;x++)eighth_residue[(uint32_t)host8(x)&65535u]=1;
  for(uint32_t r=0;r<65536;r++)if(eighth_residue[r])base_residues.push_back(r);
  cur[0]=1;
  for(int term=0;term<4;term++) {
    std::fill(next.begin(),next.end(),0);
    for(uint32_t i=0;i<65536;i++)if(cur[i])
      for(uint32_t r:base_residues)
        next[(i+r)&65535u]=1;
    cur.swap(next);
  }
  uint32_t residue_words[2048]{};
  for(uint32_t i=0;i<65536;i++)if(cur[i])
    residue_words[i>>5]|=1u<<(i&31);
  uint8_t allowed12[4096]{};
  for(uint32_t i=0;i<65536;i++)if(cur[i])allowed12[i&4095u]=1;
  std::vector<uint32_t> allowed_h_words((size_t)4096*128);
  for(uint32_t b=0;b<4096;b++)for(uint32_t h=0;h<4096;h++) {
    uint64_t h2=(uint64_t)h*h;
    uint32_t h4=(uint32_t)(h2*h2)&4095u;
    if(allowed12[(b+h4)&4095u])
      allowed_h_words[(size_t)b*128+(h>>5)]|=1u<<(h&31);
  }
  uint32_t *allowed_h_d=nullptr;
  CUDA_OK(cudaMalloc(&allowed_h_d,allowed_h_words.size()*sizeof(uint32_t)));
  CUDA_OK(cudaMemcpy(allowed_h_d,allowed_h_words.data(),
    allowed_h_words.size()*sizeof(uint32_t),cudaMemcpyHostToDevice));
  unsigned __int128 lim=host8(R);
  std::vector<U128> hb(V2_PARTS+1);
  for(uint32_t i=0;i<=V2_PARTS;i++) {
    long double q=(long double)i/V2_PARTS;
    unsigned __int128 x=i==V2_PARTS?lim:
      (unsigned __int128)(std::pow(q,1.6L)*(long double)lim);
    hb[i]={(uint64_t)x,(uint64_t)(x>>64)};
  }
  U128 *bounds_d=nullptr;CUDA_OK(cudaMalloc(&bounds_d,hb.size()*sizeof(U128)));
  CUDA_OK(cudaMemcpy(bounds_d,hb.data(),hb.size()*sizeof(U128),cudaMemcpyHostToDevice));
  size_t bloom_bytes=(size_t)V2_PARTS*(1ull<<V2_WORD_BITS)*sizeof(uint32_t);
  uint32_t *blooms_d=nullptr;CUDA_OK(cudaMalloc(&blooms_d,bloom_bytes));
  CUDA_OK(cudaMemset(blooms_d,0,bloom_bytes));
  uint64_t cube=(uint64_t)R*R*R;
  int blocks=(int)std::min<uint64_t>((cube+255)/256,65535);
  static constexpr int V3_THREADS=256;
  const unsigned long long record_cap=60000000ull,hit_cap=1000000ull;
  int pair_blocks=(int)(((uint64_t)R*R+V3_THREADS-1)/V3_THREADS);
  size_t free_bytes=0,total_bytes=0;
  CUDA_OK(cudaMemGetInfo(&free_bytes,&total_bytes));
  std::fprintf(stderr,
    "============================================================\n"
    " EIGHTH-SEARCH V3 STARTUP\n"
    " GPU                         : %s\n"
    " Radius                      : %u\n"
    " Initial search partitions   : 8\n"
    " Bloom subpartitions         : %u\n"
    " Bloom memory                : %.2f GiB\n"
    " Candidate capacity/range    : 60,000,000 records (%.2f GiB)\n"
    " GPU memory free / total     : %.2f / %.2f GiB\n"
    " Arithmetic                  : exact two-limb 128-bit\n"
    " Modular pruning             : exact modulo 2^12\n"
    " Overflow handling           : recursive range splitting\n"
    " Note                        : final partition count may exceed 8\n"
    "============================================================\n"
    "Building all Bloom filters...\n",
    prop.name,R,V2_PARTS,bloom_bytes/(double)(1ull<<30),
    record_cap*sizeof(Entry)/(double)(1ull<<30),
    free_bytes/(double)(1ull<<30),total_bytes/(double)(1ull<<30));
  v2_build_blooms<<<blocks,256>>>(R,bounds_d,blooms_d);
  CUDA_OK(cudaGetLastError());CUDA_OK(cudaDeviceSynchronize());

  Hit *hits_d=nullptr;CUDA_OK(cudaMalloc(&hits_d,hit_cap*sizeof(Hit)));
  unsigned long long *counters_d=nullptr;CUDA_OK(cudaMalloc(&counters_d,3*sizeof(unsigned long long)));
  CUDA_OK(cudaMemset(counters_d,0,3*sizeof(unsigned long long)));
  uint64_t total=0;
  unsigned long long processed_hits=0;
  std::unordered_set<std::string> seen;
  uint64_t seven=0,eight=0,duplicates=0;
  std::vector<std::pair<unsigned __int128,unsigned __int128>> pending;
  for(uint32_t part=V2_PARTS;part>0;part-=8) {
    unsigned __int128 lo=((unsigned __int128)hb[part-8].hi<<64)|hb[part-8].lo;
    unsigned __int128 hi=((unsigned __int128)hb[part].hi<<64)|hb[part].lo;
    pending.emplace_back(lo,hi);
  }
  uint64_t completed=0;
  while(!pending.empty()) {
    auto range=pending.back();pending.pop_back();
    U128 low{(uint64_t)range.first,(uint64_t)(range.first>>64)};
    U128 high{(uint64_t)range.second,(uint64_t)(range.second>>64)};
    thrust::device_vector<Entry> input((size_t)record_cap);
    unsigned long long *used_d=nullptr;CUDA_OK(cudaMalloc(&used_d,sizeof(*used_d)));
    CUDA_OK(cudaMemset(used_d,0,sizeof(*used_d)));
    v3_generate128<<<pair_blocks,V3_THREADS>>>(R,low,high,bounds_d,blooms_d,allowed_h_d,
      thrust::raw_pointer_cast(input.data()),used_d,record_cap);
    CUDA_OK(cudaGetLastError());CUDA_OK(cudaDeviceSynchronize());
    unsigned long long used=0;CUDA_OK(cudaMemcpy(&used,used_d,sizeof(used),cudaMemcpyDeviceToHost));
    CUDA_OK(cudaFree(used_d));
    if(used>record_cap) {
      input.clear();input.shrink_to_fit();
      unsigned __int128 mid=range.first+(range.second-range.first)/2;
      if(mid==range.first){std::fprintf(stderr,"v3 unsplittable overflow\n");return 3;}
      pending.emplace_back(mid,range.second);
      pending.emplace_back(range.first,mid);
      std::fprintf(stderr,"v3 split oversized range (%llu candidates)\n",used);
      continue;
    }
    input.resize((size_t)used);total+=used;
    size_t temp_bytes=0;CUDA_OK(cub::DeviceRadixSort::SortKeys(nullptr,temp_bytes,
      (const Entry*)nullptr,(Entry*)nullptr,used,EntryDecomposer{},0,128));
    thrust::device_vector<Entry> sorted((size_t)used);
    void *temp=nullptr;CUDA_OK(cudaMalloc(&temp,temp_bytes));
    CUDA_OK(cub::DeviceRadixSort::SortKeys(temp,temp_bytes,
      thrust::raw_pointer_cast(input.data()),thrust::raw_pointer_cast(sorted.data()),
      used,EntryDecomposer{},0,128));
    CUDA_OK(cudaDeviceSynchronize());CUDA_OK(cudaFree(temp));
    input.clear();input.shrink_to_fit();
    int scan_blocks=(int)std::min<unsigned long long>((used+255)/256,65535);
    filter_collision_runs<<<scan_blocks,256>>>(thrust::raw_pointer_cast(sorted.data()),used,
      hits_d,hit_cap,counters_d,counters_d+1,counters_d+2);
    CUDA_OK(cudaGetLastError());CUDA_OK(cudaDeviceSynchronize());
    unsigned long long current_hits=0;
    CUDA_OK(cudaMemcpy(&current_hits,counters_d,sizeof(current_hits),cudaMemcpyDeviceToHost));
    if(current_hits>hit_cap){std::fprintf(stderr,"v3 hit overflow: %llu\n",current_hits);return 4;}
    std::vector<Hit> fresh((size_t)(current_hits-processed_hits));
    if(!fresh.empty()) CUDA_OK(cudaMemcpy(fresh.data(),hits_d+processed_hits,
      fresh.size()*sizeof(Hit),cudaMemcpyDeviceToHost));
    for(const Hit &z:fresh) {
      uint32_t hs=square_root_exact(eh(z.u)),ks=square_root_exact(eh(z.v));
      std::string key=canonical_qualified(z.u,z.v,hs,ks);
      if(!seen.insert(key).second){duplicates++;continue;}
      if(hs&&ks)eight++;else seven++;
      char note[120];
      if(hs&&ks)std::snprintf(note,sizeof(note),
        "  [8 EIGHTH POWERS: h=%u^2, k=%u^2]",hs,ks);
      else if(hs)std::snprintf(note,sizeof(note),
        "  [7 EIGHTH POWERS: h=%u^2]",hs);
      else std::snprintf(note,sizeof(note),
        "  [7 EIGHTH POWERS: k=%u^2]",ks);
      print_solution(stdout,z.u,z.v,note);
      std::fflush(stdout);
    }
    processed_hits=current_hits;
    completed++;
    std::fprintf(stderr,
      "v3 partition %" PRIu64 " complete: %llu retained; %zu range(s) pending\n",
      completed,used,pending.size());
  }
  unsigned long long counters[3];CUDA_OK(cudaMemcpy(counters,counters_d,sizeof(counters),cudaMemcpyDeviceToHost));
  std::fprintf(stderr,
    "v3 points=%" PRIu64 "; groups=%llu; primitive unique=%zu; "
    "nonprimitive=%llu; duplicates=%" PRIu64 "\n",
    total,counters[1],seen.size(),counters[2],duplicates);
  std::fprintf(stderr,"v3 exactly7=%" PRIu64 "; all8=%" PRIu64 "\n",seven,eight);
  CUDA_OK(cudaFree(counters_d));CUDA_OK(cudaFree(hits_d));
  CUDA_OK(cudaFree(allowed_h_d));
  CUDA_OK(cudaFree(blooms_d));CUDA_OK(cudaFree(bounds_d));
}
#endif


struct Four { U128 value; uint64_t meta; };
struct FourDecomposer {
  __host__ __device__ auto operator()(Four &e) const {
    return ::cuda::std::tie(e.value.hi,e.value.lo);
  }
};
__host__ __device__ static inline uint64_t pack4(uint32_t a,uint32_t b,uint32_t c,uint32_t d) {
  return a|((uint64_t)b<<11)|((uint64_t)c<<22)|((uint64_t)d<<33);
}
__host__ __device__ static inline uint32_t fbase(const Four &f,int i) {
  return (f.meta>>(11*i))&2047;
}
struct HashSlot { U128 key; uint32_t first,used; };
struct V4Hit { Four four; Entry other; };

#ifdef EIGHTH_V5_PRECOMPUTED_FOURTHS
#define V4_FOURTH_ARG const U128 *fourths,
#define V4_FOURTH_VALUE(x) fourths[(x)]
#define V4_FOURTH_PASS fourths_d,
#else
#define V4_FOURTH_ARG
#define V4_FOURTH_VALUE(x) fourth((x))
#define V4_FOURTH_PASS
#endif
#ifdef EIGHTH_V5_SKIP_SQUARE_H
#define V4_SQUARE_ARG const uint8_t *square_h,
#define V4_SKIP_SQUARE(h) if(square_h[(h)]){(h)++;continue;}
#define V4_SQUARE_PASS square_h_d,
#else
#define V4_SQUARE_ARG
#define V4_SKIP_SQUARE(h)
#define V4_SQUARE_PASS
#endif

#ifdef EIGHTH_V5_LARGE_BLOOM
static constexpr uint32_t V4_BLOOM_WORD_BITS=27; // 512 MiB
__device__ static inline uint64_t v4_bloom_bit(U128 x) {
  uint64_t z=x.lo^(x.hi*0x9e3779b97f4a7c15ULL);
  return (z*0xd6e8feb86659fd93ULL)>>(64-(V4_BLOOM_WORD_BITS+5));
}
__device__ static inline void v4_bloom_add(uint32_t *b,U128 x) {
  uint64_t bit=v4_bloom_bit(x);atomicOr(&b[bit>>5],1u<<(bit&31));
}
__device__ static inline bool v4_bloom_has(const uint32_t *b,U128 x) {
  uint64_t bit=v4_bloom_bit(x);return b[bit>>5]&(1u<<(bit&31));
}
#else
static constexpr uint32_t V4_BLOOM_WORD_BITS=BLOOM_WORD_BITS;
__device__ static inline void v4_bloom_add(uint32_t *b,U128 x){bloom_add(b,x);}
__device__ static inline bool v4_bloom_has(const uint32_t *b,U128 x){return bloom_has(b,x);}
#endif

__global__ void generate_four(uint32_t R,U128 low,U128 high,Four *out,
  unsigned long long *used,unsigned long long capacity) {
  uint64_t square=(uint64_t)R*R;
  for(uint64_t rank=(uint64_t)blockIdx.x*blockDim.x+threadIdx.x;
      rank<square;rank+=(uint64_t)gridDim.x*blockDim.x) {
    uint32_t a=rank/R+1,b=rank%R+1;
    if(a>b)continue;
    U128 ab=add(eighth(a),eighth(b));
    for(uint32_t c=b;c<=R;c++) {
      U128 base=add(ab,eighth(c));
      if(!lt(base,high))break;
      uint32_t l=c,r=R+1;
      while(l<r){uint32_t m=l+(r-l)/2;if(!lt(add(base,eighth(m)),low))r=m;else l=m+1;}
      uint32_t first=l;r=R+1;
      while(l<r){uint32_t m=l+(r-l)/2;if(!lt(add(base,eighth(m)),high))r=m;else l=m+1;}
      uint32_t count=l-first;
      if(!count)continue;
      unsigned long long pos=atomicAdd(used,(unsigned long long)count);
      for(uint32_t n=0;n<count;n++)if(pos+n<capacity) {
        uint32_t d=first+n;
        out[pos+n]={add(base,eighth(d)),pack4(a,b,c,d)};
      }
    }
    // Also generate the canonical tuples with exactly one zero:
    // 0^8 + a^8 + b^8 + c^8, where 1 <= a <= b <= c <= R.
    U128 base=add(eighth(a),eighth(b));
    if(lt(base,high)) {
      uint32_t l=b,r=R+1;
      while(l<r){uint32_t m=l+(r-l)/2;if(!lt(add(base,eighth(m)),low))r=m;else l=m+1;}
      uint32_t first=l;r=R+1;
      while(l<r){uint32_t m=l+(r-l)/2;if(!lt(add(base,eighth(m)),high))r=m;else l=m+1;}
      uint32_t count=l-first;
      if(count) {
        unsigned long long pos=atomicAdd(used,(unsigned long long)count);
        for(uint32_t n=0;n<count;n++)if(pos+n<capacity) {
          uint32_t c=first+n;
          out[pos+n]={add(base,eighth(c)),pack4(0,a,b,c)};
        }
      }
    }
  }
}

__global__ void four_bloom(const Four *a,uint64_t n,uint32_t *bloom) {
  for(uint64_t i=(uint64_t)blockIdx.x*blockDim.x+threadIdx.x;i<n;
      i+=(uint64_t)gridDim.x*blockDim.x)v4_bloom_add(bloom,a[i].value);
}
__global__ void build_hash(const Four *a,uint64_t n,HashSlot *table,uint64_t mask) {
  for(uint64_t i=(uint64_t)blockIdx.x*blockDim.x+threadIdx.x;i<n;
      i+=(uint64_t)gridDim.x*blockDim.x) {
    if(i&&eq(a[i-1].value,a[i].value))continue;
    uint64_t slot=mix64(a[i].value.lo^mix64(a[i].value.hi))&mask;
    while(atomicCAS(&table[slot].used,0u,1u)!=0u)slot=(slot+1)&mask;
    table[slot].key=a[i].value;table[slot].first=(uint32_t)i;
  }
}
__device__ static int hash_find(const HashSlot *table,uint64_t mask,U128 key) {
  uint64_t slot=mix64(key.lo^mix64(key.hi))&mask;
  while(table[slot].used) {
    if(eq(table[slot].key,key))return (int)table[slot].first;
    slot=(slot+1)&mask;
  }
  return -1;
}
__device__ static bool v4_disjoint(const Four &f,const Entry &e) {
  uint32_t q[3]={ea(e),eb(e),ec(e)};
  for(int i=0;i<4;i++)for(int j=0;j<3;j++)if(fbase(f,i)==q[j])return false;
  return true;
}
__device__ static void v4_probe(const Entry &e,const uint32_t *bloom,
  const HashSlot *table,uint64_t mask,const Four *four,uint64_t four_n,
  V4Hit *hits,unsigned long long *hit_count,unsigned long long hit_cap) {
  if(!v4_bloom_has(bloom,e.value))return;
  int first4=hash_find(table,mask,e.value);
  if(first4<0)return;
  for(uint64_t x=first4;x<four_n&&eq(four[x].value,e.value);x++) {
    if(!v4_disjoint(four[x],e))continue;
    unsigned long long pos=atomicAdd(hit_count,1ull);
    if(pos<hit_cap)hits[pos]={four[x],e};
  }
}

__global__ void query_four(uint32_t R,U128 low,U128 high,const uint32_t *allowed_h,
  const uint32_t *bloom,const HashSlot *table,uint64_t mask,const Four *four,
  uint64_t four_n,V4_FOURTH_ARG V4_SQUARE_ARG V4Hit *hits,unsigned long long *hit_count,
  unsigned long long hit_cap) {
  uint64_t square=(uint64_t)R*R;
  for(uint64_t rank=(uint64_t)blockIdx.x*blockDim.x+threadIdx.x;
      rank<square;rank+=(uint64_t)gridDim.x*blockDim.x) {
    uint32_t a=rank/R+1,b=rank%R+1;
    if(a>b)continue;
    U128 ab=add(eighth(a),eighth(b));
    for(uint32_t c=b;c<=R;c++) {
      U128 base=add(ab,eighth(c));
      if(!lt(base,high))break;
      uint64_t cap=(uint64_t)R*R,l=0,r=cap+1;
      while(l<r){uint64_t m=l+(r-l)/2;if(!lt(add(base,V4_FOURTH_VALUE(m)),low))r=m;else l=m+1;}
      uint64_t first=l;r=cap+1;
      while(l<r){uint64_t m=l+(r-l)/2;if(!lt(add(base,V4_FOURTH_VALUE(m)),high))r=m;else l=m+1;}
      uint32_t br=base.lo&4095u;uint64_t h=first;
      while(h<l) {
        uint32_t hr=h&4095u,word=hr>>5,off=hr&31;
        uint32_t hm=__ldg(&allowed_h[(uint64_t)br*128+word])&(~0u<<off);
        if(!hm){h+=32-off;continue;}
        uint32_t bit=__ffs(hm)-1;uint64_t candidate=(h&~31ull)+bit;
        if(candidate>=l)break;h=candidate;
        V4_SKIP_SQUARE(h)
        Entry e{add(base,V4_FOURTH_VALUE(h)),pack_meta(a,b,c,(uint32_t)h)};
        v4_probe(e,bloom,table,mask,four,four_n,hits,hit_count,hit_cap);
        h++;
      }
    }
    // Also query the canonical triples with exactly one zero:
    // 0^8 + a^8 + b^8 + h^4, where 1 <= a <= b <= R.
    U128 base=ab;
    if(lt(base,high)) {
      uint64_t cap=(uint64_t)R*R,l=0,r=cap+1;
      while(l<r){uint64_t m=l+(r-l)/2;if(!lt(add(base,V4_FOURTH_VALUE(m)),low))r=m;else l=m+1;}
      uint64_t first=l;r=cap+1;
      while(l<r){uint64_t m=l+(r-l)/2;if(!lt(add(base,V4_FOURTH_VALUE(m)),high))r=m;else l=m+1;}
      uint32_t br=base.lo&4095u;uint64_t h=first;
      while(h<l) {
        uint32_t hr=h&4095u,word=hr>>5,off=hr&31;
        uint32_t hm=__ldg(&allowed_h[(uint64_t)br*128+word])&(~0u<<off);
        if(!hm){h+=32-off;continue;}
        uint32_t bit=__ffs(hm)-1;uint64_t candidate=(h&~31ull)+bit;
        if(candidate>=l)break;h=candidate;
        V4_SKIP_SQUARE(h)
        Entry e{add(base,V4_FOURTH_VALUE(h)),pack_meta(0,a,b,(uint32_t)h)};
        v4_probe(e,bloom,table,mask,four,four_n,hits,hit_count,hit_cap);
        h++;
      }
    }
  }
}

static bool v4_primitive(const Four &f,const Entry &e) {
  uint32_t g=0;
  for(int i=0;i<4;i++)g=std::gcd(g,fbase(f,i));
  g=std::gcd(g,ea(e));g=std::gcd(g,eb(e));g=std::gcd(g,ec(e));
  for(uint32_t p=2;(uint64_t)p*p<=g;p++)if(g%p==0) {
    if(eh(e)%((uint64_t)p*p)==0)return false;
    while(g%p==0)g/=p;
  }
  return g<=1||eh(e)%((uint64_t)g*g);
}
static std::string v4_key(const Four &f,const Entry &e) {
  std::ostringstream s;s<<"7|";
  for(int i=0;i<4;i++)s<<fbase(f,i)<<',';
  s<<"="<<ea(e)<<','<<eb(e)<<','<<ec(e)<<",F"<<eh(e);
  return s.str();
}
static void v4_print(const Four &f,const Entry &e) {
  std::printf("%u^8 + %u^8 + %u^8 + %u^8 = %u^8 + %u^8 + %u^8 + %u^4  [sum=",
    fbase(f,0),fbase(f,1),fbase(f,2),fbase(f,3),ea(e),eb(e),ec(e),eh(e));
  fprint128(stdout,f.value);std::puts("]");std::fflush(stdout);
}

int main(int argc,char **argv) {
  uint32_t R=argc>1?std::strtoul(argv[1],nullptr,10):300;
  if(R<2||R>1100){std::fprintf(stderr,"v4 supports radius 2..1100\n");return 2;}
  cudaDeviceProp prop{};CUDA_OK(cudaGetDeviceProperties(&prop,0));
  unsigned __int128 lim=host8(R);
  long double scale=std::pow((long double)R/300.0L,4.0L);
  uint32_t parts=64*std::max<uint32_t>(1,(uint32_t)std::ceil(scale));
  std::vector<U128> bounds(parts+1);
  for(uint32_t i=0;i<=parts;i++) {
    long double q=(long double)i/parts;
    unsigned __int128 x=i==parts?lim:(unsigned __int128)(std::pow(q,2.0L)*(long double)lim);
    bounds[i]={(uint64_t)x,(uint64_t)(x>>64)};
  }
  std::vector<uint8_t> residues(4096),cur(4096),next(4096),three(4096);
  std::vector<uint32_t> roots;
  for(uint32_t x=1;x<=R;x++)residues[(uint32_t)host8(x)&4095u]=1;
  for(uint32_t i=0;i<4096;i++)if(residues[i])roots.push_back(i);
  cur[0]=1;
  for(int t=0;t<4;t++){std::fill(next.begin(),next.end(),0);
    for(uint32_t i=0;i<4096;i++)if(cur[i])for(uint32_t q:roots)next[(i+q)&4095u]=1;
    cur.swap(next);
    if(t==2)three=cur;
  }
  // A generated four-tuple has either four positive bases or one zero and
  // three positive bases, so both residue sets must pass the query filter.
  for(uint32_t i=0;i<4096;i++)cur[i]|=three[i];
  std::vector<uint32_t> ah((size_t)4096*128);
  for(uint32_t b=0;b<4096;b++)for(uint32_t h=0;h<4096;h++){
    uint64_t h2=(uint64_t)h*h;if(cur[(b+(h2*h2&4095))&4095])ah[(size_t)b*128+(h>>5)]|=1u<<(h&31);}
  uint32_t *ah_d=nullptr;CUDA_OK(cudaMalloc(&ah_d,ah.size()*4));
  CUDA_OK(cudaMemcpy(ah_d,ah.data(),ah.size()*4,cudaMemcpyHostToDevice));
#ifdef EIGHTH_V5_PRECOMPUTED_FOURTHS
  std::vector<U128> fourths((size_t)R*R+1);
  for(uint64_t h=0;h<fourths.size();h++)fourths[h]=fourth(h);
  U128 *fourths_d=nullptr;CUDA_OK(cudaMalloc(&fourths_d,fourths.size()*sizeof(U128)));
  CUDA_OK(cudaMemcpy(fourths_d,fourths.data(),fourths.size()*sizeof(U128),cudaMemcpyHostToDevice));
#endif
#ifdef EIGHTH_V5_SKIP_SQUARE_H
  std::vector<uint8_t> square_h((size_t)R*R+1);
  for(uint32_t x=1;x<=R;x++)square_h[(uint64_t)x*x]=1;
  uint8_t *square_h_d=nullptr;CUDA_OK(cudaMalloc(&square_h_d,square_h.size()));
  CUDA_OK(cudaMemcpy(square_h_d,square_h.data(),square_h.size(),cudaMemcpyHostToDevice));
#endif
  uint64_t square=(uint64_t)R*R;int blocks=(square+255)/256;
  constexpr unsigned long long FOUR_CAP=20000000,HIT_CAP=1000000;
  V4Hit *hits_d=nullptr;CUDA_OK(cudaMalloc(&hits_d,HIT_CAP*sizeof(V4Hit)));
  std::unordered_set<std::string> seen;unsigned long long emitted_hits=0;
  std::fprintf(stderr,
#if defined(EIGHTH_V5_LARGE_BLOOM) || defined(EIGHTH_V5_PRECOMPUTED_FOURTHS) || defined(EIGHTH_V5_SKIP_SQUARE_H)
    "V5 exact four-eighth hash join; GPU=%s; R=%u; partitions=%u; four-cap=%llu\n",
#else
    "V4 exact four-eighth hash join; GPU=%s; R=%u; partitions=%u; four-cap=%llu\n",
#endif
    prop.name,R,parts,FOUR_CAP);
  for(uint32_t p=0;p<parts;p++) {
    thrust::device_vector<Four> input(FOUR_CAP);
    unsigned long long *used_d=nullptr;CUDA_OK(cudaMalloc(&used_d,8));CUDA_OK(cudaMemset(used_d,0,8));
    generate_four<<<blocks,256>>>(R,bounds[p],bounds[p+1],
      thrust::raw_pointer_cast(input.data()),used_d,FOUR_CAP);
    CUDA_OK(cudaDeviceSynchronize());unsigned long long n=0;
    CUDA_OK(cudaMemcpy(&n,used_d,8,cudaMemcpyDeviceToHost));CUDA_OK(cudaFree(used_d));
    if(n>FOUR_CAP){std::fprintf(stderr,"v4 four partition overflow %u: %llu\n",p+1,n);return 3;}
    input.resize(n);
    size_t temp_n=0;CUDA_OK(cub::DeviceRadixSort::SortKeys(nullptr,temp_n,
      (const Four*)nullptr,(Four*)nullptr,n,FourDecomposer{},0,128));
    thrust::device_vector<Four> sorted(n);void *temp=nullptr;CUDA_OK(cudaMalloc(&temp,temp_n));
    CUDA_OK(cub::DeviceRadixSort::SortKeys(temp,temp_n,
      thrust::raw_pointer_cast(input.data()),thrust::raw_pointer_cast(sorted.data()),
      n,FourDecomposer{},0,128));CUDA_OK(cudaDeviceSynchronize());CUDA_OK(cudaFree(temp));
    input.clear();input.shrink_to_fit();
    uint64_t slots=1;while(slots<n*2)slots<<=1;
    HashSlot *table=nullptr;CUDA_OK(cudaMalloc(&table,slots*sizeof(HashSlot)));
    CUDA_OK(cudaMemset(table,0,slots*sizeof(HashSlot)));
    int sb=std::min<uint64_t>((n+255)/256,65535);
    build_hash<<<sb,256>>>(thrust::raw_pointer_cast(sorted.data()),n,table,slots-1);
    uint32_t *bloom=nullptr;CUDA_OK(cudaMalloc(&bloom,(1ull<<V4_BLOOM_WORD_BITS)*4));
    CUDA_OK(cudaMemset(bloom,0,(1ull<<V4_BLOOM_WORD_BITS)*4));
    four_bloom<<<sb,256>>>(thrust::raw_pointer_cast(sorted.data()),n,bloom);
    unsigned long long *hc_d=nullptr;CUDA_OK(cudaMalloc(&hc_d,8));CUDA_OK(cudaMemset(hc_d,0,8));
    query_four<<<blocks,256>>>(R,bounds[p],bounds[p+1],ah_d,bloom,table,slots-1,
      thrust::raw_pointer_cast(sorted.data()),n,V4_FOURTH_PASS V4_SQUARE_PASS hits_d,hc_d,HIT_CAP);
    CUDA_OK(cudaDeviceSynchronize());unsigned long long hc=0;
    CUDA_OK(cudaMemcpy(&hc,hc_d,8,cudaMemcpyDeviceToHost));CUDA_OK(cudaFree(hc_d));
    if(hc>HIT_CAP){std::fprintf(stderr,"v4 hit overflow\n");return 4;}
    std::vector<V4Hit> hits(hc);if(hc)CUDA_OK(cudaMemcpy(hits.data(),hits_d,hc*sizeof(V4Hit),cudaMemcpyDeviceToHost));
    for(auto &z:hits)if(v4_primitive(z.four,z.other)) {
      auto key=v4_key(z.four,z.other);if(seen.insert(key).second)v4_print(z.four,z.other);
    }
    emitted_hits+=hc;CUDA_OK(cudaFree(bloom));CUDA_OK(cudaFree(table));
    std::fprintf(stderr,"v4 partition %u/%u: %llu four-tuples, %llu raw hits, %zu unique\n",
      p+1,parts,n,hc,seen.size());
  }
  CUDA_OK(cudaFree(hits_d));CUDA_OK(cudaFree(ah_d));
#ifdef EIGHTH_V5_PRECOMPUTED_FOURTHS
  CUDA_OK(cudaFree(fourths_d));
#endif
#ifdef EIGHTH_V5_SKIP_SQUARE_H
  CUDA_OK(cudaFree(square_h_d));
#endif
  std::fprintf(stderr,"v4 complete: %zu primitive unique; %llu raw hits\n",seen.size(),emitted_hits);
}
