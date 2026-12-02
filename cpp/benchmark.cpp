// Same synchronous RKNN API, RGB input and float output copy as Python.
// Build on the board: g++ -O3 -std=c++17
//   -Ivendor cpp/benchmark.cpp -ldl -o cpp/benchmark
#include "rknn_api.h"
#include <dlfcn.h>
#include <cstdio>
#include <cstring>
#include <chrono>
#include <vector>
#include <stdexcept>
using Clock=std::chrono::steady_clock;
double seconds(Clock::time_point t){return std::chrono::duration<double>(Clock::now()-t).count();}
std::vector<unsigned char> read(const char* path){
    FILE* f=fopen(path,"rb"); if(!f)throw std::runtime_error("Cannot open input");
    fseek(f,0,SEEK_END); long n=ftell(f); rewind(f);
    if(n<=0){fclose(f);throw std::runtime_error("Empty input");}
    std::vector<unsigned char> b(n);
    if(fread(b.data(),1,n,f)!=(size_t)n){fclose(f);throw std::runtime_error("Short read");}
    fclose(f);return b;
}
void check(int code){if(code)throw std::runtime_error("RKNN API returned error");}
int main(int argc,char** argv){
 if(argc!=5){fprintf(stderr,"model.rknn rgb.raw alpha.f32 iterations\n");return 2;}
 rknn_context ctx=0;void* lib=nullptr;
 try{
  int iterations=0; for(const char* c=argv[4];*c;c++){if(*c<'0'||*c>'9')throw std::runtime_error("Bad iterations");iterations=iterations*10+(*c-'0');}
  if(iterations<1||iterations>10000)throw std::runtime_error("Bad iterations");
  lib=dlopen("/usr/lib/librknnrt.so",RTLD_NOW);if(!lib)throw std::runtime_error(dlerror());
  #define API(n) auto n=reinterpret_cast<decltype(&::n)>(dlsym(lib,#n));if(!n)throw std::runtime_error(#n)
  API(rknn_init);API(rknn_query);API(rknn_inputs_set);API(rknn_run);
  API(rknn_outputs_get);API(rknn_outputs_release);API(rknn_destroy);
  auto model=read(argv[1]); auto rgb=read(argv[2]);
  check(rknn_init(&ctx,model.data(),model.size(),0,nullptr));
  rknn_input_output_num counts{};check(rknn_query(ctx,RKNN_QUERY_IN_OUT_NUM,&counts,sizeof(counts)));
  if(counts.n_input!=1||counts.n_output!=1)throw std::runtime_error("Expected single input/output");
  rknn_tensor_attr attr{};check(rknn_query(ctx,RKNN_QUERY_OUTPUT_ATTR,&attr,sizeof(attr)));
  rknn_tensor_attr input{};check(rknn_query(ctx,RKNN_QUERY_INPUT_ATTR,&input,sizeof(input)));
  if(rgb.size()!=input.n_elems)throw std::runtime_error("Wrong RGB buffer size");
  std::vector<float> alpha(attr.n_elems);
  double totals[5]{};double wall=0;
  for(int i=-3;i<iterations;i++){
    auto whole=Clock::now();auto t=whole;
    rknn_input in{};in.buf=rgb.data();in.size=rgb.size();in.type=RKNN_TENSOR_UINT8;in.fmt=RKNN_TENSOR_NHWC;
    check(rknn_inputs_set(ctx,1,&in)); double a=seconds(t);t=Clock::now();
    check(rknn_run(ctx,nullptr));double b=seconds(t);t=Clock::now();
    rknn_output out{};out.want_float=1;check(rknn_outputs_get(ctx,1,&out,nullptr));double c=seconds(t);t=Clock::now();
    if(out.size!=alpha.size()*sizeof(float))throw std::runtime_error("Wrong output size");
    memcpy(alpha.data(),out.buf,out.size);double d=seconds(t);t=Clock::now();
    check(rknn_outputs_release(ctx,1,&out));double e=seconds(t);
    if(i>=0){wall+=seconds(whole);totals[0]+=a;totals[1]+=b;totals[2]+=c;totals[3]+=d;totals[4]+=e;}
  }
  check(rknn_destroy(ctx));ctx=0;
  FILE* f=fopen(argv[3],"wb");if(!f)throw std::runtime_error("Cannot write output");
  bool ok=fwrite(alpha.data(),sizeof(float),alpha.size(),f)==alpha.size();fclose(f);
  if(!ok)throw std::runtime_error("Short output write");
  printf("{\"iterations\":%d,\"mean_ms\":%.6f,\"fps\":%.6f,\"stages_ms\":[",iterations,1000*wall/iterations,iterations/wall);
  for(int j=0;j<5;j++)printf("%s%.6f",j?",":"",1000*totals[j]/iterations);
  printf("]}\n");dlclose(lib);return 0;
 }catch(const std::exception& e){
  fprintf(stderr,"%s\n",e.what());
  if(ctx&&lib){auto destroy=reinterpret_cast<decltype(&::rknn_destroy)>(dlsym(lib,"rknn_destroy"));if(destroy)destroy(ctx);}
  if(lib)dlclose(lib);return 1;
 }
}
