// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 the YASAKANI authors
#include "q4_lora.hpp"
#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
using namespace yskn_q4;
static void ck(cudaError_t e) { if (e != cudaSuccess) { std::fprintf(stderr,"CUDA: %s\n",cudaGetErrorString(e)); std::exit(1); } }
static void require(bool b, const char* msg) { if (!b) { std::fprintf(stderr,"FAIL: %s\n",msg); std::exit(1); } }
template<class T> static T* alloc(size_t n) { T* p; ck(cudaMalloc(&p,n*sizeof(T))); return p; }
// A copy from pageable memory may return before it ends, and the test stream does not wait for the default one.
template<class T> static void upload(T* p,const std::vector<T>& v) { ck(cudaMemcpy(p,v.data(),v.size()*sizeof(T),cudaMemcpyHostToDevice)); ck(cudaDeviceSynchronize()); }
template<class T> static std::vector<T> download(T* p,size_t n) { std::vector<T> v(n); ck(cudaMemcpy(v.data(),p,n*sizeof(T),cudaMemcpyDeviceToHost)); return v; }
static bool same(const std::vector<float>& a,const std::vector<float>& b) { return a.size()==b.size() && !std::memcmp(a.data(),b.data(),a.size()*sizeof(float)); }
static void test(int T,int d,int rows,int stride,bool qkv) {
  constexpr int r=32; const int R=qkv?96:32, xs=d+7;
  std::vector<LoraSegment> seg=qkv ? std::vector<LoraSegment>{{0,8192,0},{8192,8704,32},{8704,9216,64}} : std::vector<LoraSegment>{{0,rows,0}};
  std::vector<__half> a(size_t(R)*d),b(size_t(rows)*r);
  std::vector<float> x(size_t(T)*xs), initial(size_t(T)*stride);
  for(size_t i=0;i<a.size();++i) a[i]=__float2half(float(int((i*17+3)%127)-63)/256.f);
  for(size_t i=0;i<b.size();++i) b[i]=__float2half(float(int((i*13+7)%113)-56)/256.f);
  for(size_t i=0;i<x.size();++i) x[i]=float(int((i*19+11)%109)-54)/128.f;
  for(size_t i=0;i<initial.size();++i) initial[i]=float(int(i%37)-18)/16.f;
  auto da=alloc<__half>(a.size()), db=alloc<__half>(b.size()); auto dx=alloc<float>(x.size()),dy=alloc<float>(initial.size()),du=alloc<float>(size_t(T)*R);
  upload(da,a);upload(db,b);upload(dx,x);upload(dy,initial);
  cudaStream_t stream; ck(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
  auto run=[&](float s) { return launch_q4_lora(da,db,dx,dy,du,T,d,rows,r,R,xs,stride,seg.data(),int(seg.size()),s,stream); };
  ck(run(0)); ck(cudaStreamSynchronize(stream)); require(same(initial,download(dy,initial.size())),"scale zero changes y");
  ck(run(0.75f)); ck(cudaStreamSynchronize(stream)); auto out=download(dy,initial.size());
  // Absolute + relative tolerance 3e-4 for FP32 accumulation versus double.
  std::vector<double> refu(size_t(T)*R);
  for(int t=0;t<T;++t) for(int j=0;j<R;++j) for(int k=0;k<d;++k) refu[size_t(t)*R+j]+=double(__half2float(a[size_t(j)*d+k]))*double(x[size_t(t)*xs+k]);
  for(int t=0;t<T;++t) for(int row=0;row<rows;++row) { int off=0; for(auto s:seg) if(row>=s.row_begin && row<s.row_end) off=s.u_offset; double sum=0; for(int j=0;j<r;++j) sum+=double(__half2float(b[size_t(row)*r+j]))*refu[size_t(t)*R+off+j]; double ref=initial[size_t(t)*stride+row]+0.75*sum; if (!(std::abs(out[size_t(t)*stride+row]-ref) <= 3e-4*(1+std::abs(ref)))) { std::fprintf(stderr,"reference mismatch t=%d row=%d got=%g expected=%g\n",t,row,out[size_t(t)*stride+row],ref); std::exit(1); } }
  for(int t=0;t<T;++t) for(int row=rows;row<stride;++row) require(!std::memcmp(&out[size_t(t)*stride+row],&initial[size_t(t)*stride+row],sizeof(float)),"padding changed");
  upload(dy,initial); ck(run(0.75f)); ck(cudaStreamSynchronize(stream)); require(same(out,download(dy,initial.size())),"nondeterministic");
  ck(run(0.75f)); ck(cudaStreamSynchronize(stream)); auto twice=download(dy,initial.size());
  upload(dy,initial); cudaGraph_t graph; cudaGraphExec_t exec; ck(cudaStreamBeginCapture(stream,cudaStreamCaptureModeGlobal)); ck(run(0.75f)); ck(cudaStreamEndCapture(stream,&graph)); ck(cudaGraphInstantiate(&exec,graph,nullptr,nullptr,0)); ck(cudaGraphLaunch(exec,stream)); ck(cudaGraphLaunch(exec,stream)); ck(cudaStreamSynchronize(stream)); require(same(twice,download(dy,initial.size())),"graph replay mismatch"); ck(cudaGraphExecDestroy(exec)); ck(cudaGraphDestroy(graph));
  upload(dy,initial);
  std::vector<float> initial_u(size_t(T) * R, -123.f);
  upload(du, initial_u);
  auto incomplete = seg;
  --incomplete.back().row_end;
  require(launch_q4_lora(da, db, dx, dy, du, T, d, rows, r, R, xs, stride,
                         incomplete.data(), int(incomplete.size()), 1.f, stream)
          == cudaErrorInvalidValue, "incomplete partition not rejected");
  ck(cudaStreamSynchronize(stream));
  require(same(initial_u, download(du, initial_u.size())), "invalid launch modifies u");
  require(same(initial, download(dy, initial.size())), "invalid launch modifies y");
  auto invalid=[&](const __half* aa,const __half* bb,const float* xx,float* yy,float* uu,int rank,const LoraSegment* ss,int ns,int tokens,int xstride,int ystride) { require(launch_q4_lora(aa,bb,xx,yy,uu,tokens,d,rows,rank,R,xstride,ystride,ss,ns,1.f,stream)==cudaErrorInvalidValue,"invalid accepted"); ck(cudaStreamSynchronize(stream)); require(same(initial,download(dy,initial.size())),"invalid modifies y"); require(same(initial_u,download(du,initial_u.size())),"invalid modifies u"); };
  invalid(nullptr,db,dx,dy,du,r,seg.data(),seg.size(),T,xs,stride); invalid(da,nullptr,dx,dy,du,r,seg.data(),seg.size(),T,xs,stride); invalid(da,db,nullptr,dy,du,r,seg.data(),seg.size(),T,xs,stride); invalid(da,db,dx,nullptr,du,r,seg.data(),seg.size(),T,xs,stride); invalid(da,db,dx,dy,nullptr,r,seg.data(),seg.size(),T,xs,stride); invalid(da,db,dx,dy,du,0,seg.data(),seg.size(),T,xs,stride); invalid(da,db,dx,dy,du,-1,seg.data(),seg.size(),T,xs,stride); invalid(da,db,dx,dy,du,r,nullptr,seg.size(),T,xs,stride);
  invalid(da,db,dx,dy,du,r,seg.data(),seg.size(),0,xs,stride); invalid(da,db,dx,dy,du,r,seg.data(),seg.size(),T,d-1,stride); invalid(da,db,dx,dy,du,r,seg.data(),seg.size(),T,xs,rows-1);
  auto bad=seg; bad.back().row_end=rows+1; invalid(da,db,dx,dy,du,r,bad.data(),bad.size(),T,xs,stride); bad=seg; bad.back().u_offset=R-r+1; invalid(da,db,dx,dy,du,r,bad.data(),bad.size(),T,xs,stride);
  ck(cudaStreamDestroy(stream)); ck(cudaFree(du));ck(cudaFree(dy));ck(cudaFree(dx));ck(cudaFree(db));ck(cudaFree(da));
  std::printf("PASS T=%d d=%d rows=%d stride=%d\n",T,d,rows,stride);
}
int main() { test(1,2048,9216,9216,true); test(7,2048,9216,9856,true); test(64,2048,9216,9856,true); test(7,4096,2048,2048,false); }
