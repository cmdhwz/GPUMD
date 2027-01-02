#pragma once
#include "utilities/gpu_vector.cuh"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>
#ifdef USE_NETCDF
#include <netcdf.h>
#endif

struct RingClipFrame { int step, valid, overflow; float dc, r; };
struct RingClipView {
  RingClipFrame* frames = nullptr;
  short* values = nullptr;
  int beads = 0, capacity = 0, interval = 0;
  __device__ void record(int pair, int step, float dc, float r, const float* deltas, bool valid) const
  {
    if (!frames) return;
    const size_t index = size_t(pair) * capacity + (step / interval) % capacity;
    RingClipFrame f = {step, valid ? 1 : 0, 0, dc, r};
    for (int s = 0; s < beads; ++s) {
      const float x = deltas[s] * 1000.0f;
      short q = -32768;
      if (valid && isfinite(x)) {
        if (x < -32767.0f || x > 32767.0f) ++f.overflow;
        else q = short(roundf(x));
      }
      values[index * beads + s] = q;
    }
    frames[index] = f;
  }
};

class RingClips {
  struct Entry { int pair, start, end, outcome; unsigned long long ordinal, priority; };
  struct Clip { Entry e; std::vector<RingClipFrame> frames; std::vector<short> values; };
  int pairs_ = 0, beads_ = 0, interval_ = 0, half_ = 0, capacity_ = 0, examples_ = 0;
  double dt_ = 0;
  unsigned long long ordinal_ = 0;
  GPU_Vector<RingClipFrame> frames_;
  GPU_Vector<short> values_;
  std::vector<unsigned long long> seen_;
  std::vector<Clip> clips_;
  static unsigned long long mix(unsigned long long x) {
    x += 0x9e3779b97f4a7c15ULL; x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL; return x ^ (x >> 31);
  }
  int width() const { return 2 * half_ + 1; }
  static int category(int outcome) { return outcome == 1 ? 0 : outcome == 2 ? 1 : outcome == 7 ? 2 : -1; }
#ifdef USE_NETCDF
  static void check(int code) { if (code != NC_NOERR) throw std::runtime_error(nc_strerror(code)); }
  template<class T> static void append(std::vector<unsigned char>& b, const T* p, size_t n) {
    if (!n) return; size_t old=b.size(); b.resize(old+n*sizeof(T)); std::memcpy(b.data()+old,p,n*sizeof(T));
  }
  template<class T> static void take(const std::vector<unsigned char>& b, size_t& pos, T* p, size_t n) {
    if (n > (b.size()-pos)/sizeof(T)) throw std::runtime_error("Invalid proton clip checkpoint");
    if (n) std::memcpy(p,b.data()+pos,n*sizeof(T)); pos+=n*sizeof(T);
  }
#endif
public:
  void init(int pairs, int beads, int interval, double dt_fs, int examples) {
    if (pairs <= 0 || beads <= 0 || interval <= 0 || !(dt_fs > 0) || examples < 0 || examples > 32)
      throw std::runtime_error("Invalid proton clip configuration");
    pairs_=pairs; beads_=beads; interval_=interval; dt_=dt_fs; examples_=examples;
    const double half = std::floor(5.0/(interval*dt_fs)+1e-10);
    if (half > (std::numeric_limits<int>::max()-17)/2)
      throw std::runtime_error("Proton clip window too large");
    half_=int(half); capacity_=2*half_+17;
    seen_.assign(3,0); clips_.clear(); ordinal_=0;
    if (!examples_) return;
    if (size_t(pairs_) > std::numeric_limits<size_t>::max()/size_t(capacity_)/size_t(beads_)/sizeof(short))
      throw std::runtime_error("Proton clip buffer too large");
    const size_t n=size_t(pairs_)*capacity_;
    RingClipFrame empty={-1,0,0,0,0}; frames_.resize(n,empty);
    values_.resize(n*beads_, short(-32768));
  }
  RingClipView view() {
    RingClipView v;
    if (examples_) { v.frames=frames_.data(); v.values=values_.data(); v.beads=beads_; v.capacity=capacity_; v.interval=interval_; }
    return v;
  }
  void event(int pair, int start, int end, int outcome) {
    const unsigned long long ordinal=ordinal_++;
    int cat=category(outcome); if (cat<0 || pair<0 || pair>=pairs_) return;
    ++seen_[cat]; if (!examples_) return;
    Entry e={pair,start,end,outcome,ordinal,mix((static_cast<unsigned long long>(pair)<<32) ^ static_cast<unsigned int>(start) ^ (static_cast<unsigned long long>(static_cast<unsigned int>(end))<<1) ^ static_cast<unsigned int>(outcome))};
    size_t worst=clips_.size(); int count=0;
    for (size_t i=0;i<clips_.size();++i) if (category(clips_[i].e.outcome)==cat) {
      ++count; if (worst==clips_.size() || clips_[i].e.priority>clips_[worst].e.priority) worst=i;
    }
    if (count>=examples_ && e.priority>=clips_[worst].e.priority) return;
    Clip c; c.e=e; RingClipFrame empty={-1,0,0,0,0}; c.frames.assign(width(),empty);
    c.values.assign(size_t(width())*beads_,-32768);
    if (count<examples_) clips_.push_back(std::move(c)); else clips_[worst]=std::move(c);
  }
  void flush(int step) {
    if (!examples_) return;
    for (Clip& c:clips_) for (int j=0;j<width();) {
      const long long target=static_cast<long long>(c.e.end)+static_cast<long long>(j-half_)*interval_;
      if (target<=0 || target>step || c.frames[j].step!=-1) { ++j; continue; }
      if (target < static_cast<long long>(step)-static_cast<long long>(capacity_-1)*interval_) {
        c.frames[j].step=-2; ++j; continue;
      }
      const int slot=int((target/interval_)%capacity_);
      int count=1;
      while (j+count<width() && slot+count<capacity_ && c.frames[j+count].step==-1 &&
             target+static_cast<long long>(count)*interval_<=step) ++count;
      const size_t index=size_t(c.e.pair)*capacity_+slot;
      std::vector<RingClipFrame> f(count);
      std::vector<short> v(size_t(count)*beads_);
      CHECK(gpuMemcpy(f.data(),frames_.data()+index,size_t(count)*sizeof(RingClipFrame),gpuMemcpyDeviceToHost));
      CHECK(gpuMemcpy(v.data(),values_.data()+index*beads_,v.size()*sizeof(short),gpuMemcpyDeviceToHost));
      for (int k=0;k<count;++k) if (f[k].step==target+static_cast<long long>(k)*interval_) {
        c.frames[j+k]=f[k];
        std::copy(v.begin()+size_t(k)*beads_,v.begin()+size_t(k+1)*beads_,c.values.begin()+size_t(j+k)*beads_);
      }
      j+=count;
    }
  }
  void finish(int last_step) { flush(last_step); }
#ifdef USE_NETCDF
  void save(int ncid) {
    std::vector<unsigned char> b; int config[]={pairs_,beads_,interval_,half_,capacity_,examples_};
    append(b,config,6); append(b,&dt_,1); append(b,&ordinal_,1); append(b,seen_.data(),seen_.size());
    size_t count=clips_.size(); append(b,&count,1);
    for (const Clip& c:clips_) { append(b,&c.e,1); append(b,c.frames.data(),c.frames.size()); append(b,c.values.data(),c.values.size()); }
    if (examples_) {
      std::vector<RingClipFrame> f(size_t(pairs_)*capacity_); std::vector<short> v(f.size()*beads_);
      frames_.copy_to_host(f.data()); values_.copy_to_host(v.data()); append(b,f.data(),f.size()); append(b,v.data(),v.size());
    }
    int dim,var; check(nc_redef(ncid)); check(nc_def_dim(ncid,"clip_checkpoint_bytes",b.size(),&dim));
    check(nc_def_var(ncid,"clip_checkpoint",NC_UBYTE,1,&dim,&var)); check(nc_def_var_deflate(ncid,var,1,1,2));
    check(nc_enddef(ncid)); check(nc_put_var_uchar(ncid,var,b.data()));
  }
  void load(int ncid) {
    int dim,var; size_t n; check(nc_inq_dimid(ncid,"clip_checkpoint_bytes",&dim)); check(nc_inq_dimlen(ncid,dim,&n));
    check(nc_inq_varid(ncid,"clip_checkpoint",&var));
    int ndims, ids[NC_MAX_VAR_DIMS]; nc_type type;
    check(nc_inq_var(ncid,var,nullptr,&type,&ndims,ids,nullptr));
    if (type!=NC_UBYTE || ndims!=1 || ids[0]!=dim) throw std::runtime_error("Invalid proton clip checkpoint variable");
    std::vector<unsigned char> b(n); check(nc_get_var_uchar(ncid,var,b.data()));
    size_t p=0; int config[6]; double dt; take(b,p,config,6); take(b,p,&dt,1);
    if (config[0]!=pairs_ || config[1]!=beads_ || config[2]!=interval_ || config[3]!=half_ || config[4]!=capacity_ || config[5]!=examples_ || dt!=dt_)
      throw std::runtime_error("Proton clip checkpoint configuration mismatch");
    take(b,p,&ordinal_,1); take(b,p,seen_.data(),seen_.size()); size_t count; take(b,p,&count,1);
    if (count>size_t(3)*examples_) throw std::runtime_error("Invalid proton clip checkpoint count");
    clips_.clear();
    for (size_t i=0;i<count;++i) { Clip c; take(b,p,&c.e,1);
      if (c.e.pair<0 || c.e.pair>=pairs_ || category(c.e.outcome)<0) throw std::runtime_error("Invalid proton clip checkpoint entry");
      c.frames.resize(width()); c.values.resize(size_t(width())*beads_);
      take(b,p,c.frames.data(),c.frames.size()); take(b,p,c.values.data(),c.values.size()); clips_.push_back(std::move(c)); }
    if (examples_) { std::vector<RingClipFrame> f(size_t(pairs_)*capacity_); std::vector<short> v(f.size()*beads_);
      take(b,p,f.data(),f.size()); take(b,p,v.data(),v.size()); frames_.copy_from_host(f.data()); values_.copy_from_host(v.data()); }
    if (p!=b.size()) throw std::runtime_error("Invalid proton clip checkpoint size");
  }
  void write(int ncid) {
    check(nc_redef(ncid)); int cd,sv; check(nc_def_dim(ncid,"clip_category",3,&cd));
    check(nc_def_var(ncid,"clip_seen",NC_UINT64,1,&cd,&sv));
    int ev=-1,fv=-1,qv=-1,iv=-1; int n=int(clips_.size());
    if (n) { int nd,wd,bd,ed,fd; check(nc_def_dim(ncid,"clip",n,&nd)); check(nc_def_dim(ncid,"clip_time",width(),&wd));
      check(nc_def_dim(ncid,"clip_bead",beads_,&bd)); check(nc_def_dim(ncid,"clip_event_field",5,&ed)); check(nc_def_dim(ncid,"clip_frame_field",5,&fd));
      int a[]={nd,ed}, b[]={nd,wd,fd}, c[]={nd,wd,bd}, d[]={nd,wd};
      check(nc_def_var(ncid,"clip_event",NC_INT64,2,a,&ev)); check(nc_def_var(ncid,"clip_frame",NC_FLOAT,3,b,&fv));
      check(nc_def_var(ncid,"clip_delta",NC_SHORT,3,c,&qv)); check(nc_def_var(ncid,"clip_step",NC_INT,2,d,&iv));
      check(nc_def_var_deflate(ncid,ev,1,1,2)); check(nc_def_var_deflate(ncid,fv,1,1,2)); check(nc_def_var_deflate(ncid,qv,1,1,2)); check(nc_def_var_deflate(ncid,iv,1,1,2));
      const char* ef="pair,start,end,outcome,event_ordinal"; const char* ff="step,valid,overflow,delta_centroid,R";
      check(nc_put_att_text(ncid,ev,"fields",std::strlen(ef),ef)); check(nc_put_att_text(ncid,fv,"fields",std::strlen(ff),ff));
      const float scale=0.001f; const short missing=-32768;
      check(nc_put_att_float(ncid,qv,"scale_factor",NC_FLOAT,1,&scale)); check(nc_put_att_short(ncid,qv,"missing_value",NC_SHORT,1,&missing));
    }
    check(nc_enddef(ncid)); check(nc_put_var_ulonglong(ncid,sv,seen_.data()));
    for (size_t i=0;i<clips_.size();++i) { const Clip& c=clips_[i];
      long long e[]={c.e.pair,c.e.start,c.e.end,c.e.outcome,static_cast<long long>(c.e.ordinal)};
      std::vector<float> f(size_t(width())*5); std::vector<int> steps(size_t(width()),0); for (int j=0;j<width();++j) { const RingClipFrame& x=c.frames[j];
        steps[j]=x.step; f[5*j]=float(x.step); f[5*j+1]=float(x.valid); f[5*j+2]=float(x.overflow); f[5*j+3]=x.dc; f[5*j+4]=x.r; }
      size_t s2[]={i,0}, n2[]={1,5}, s3[]={i,0,0}, nf[]={1,size_t(width()),5}, nq[]={1,size_t(width()),size_t(beads_)};
      size_t ns[]={1,size_t(width())}; check(nc_put_vara_int(ncid,iv,s2,ns,steps.data()));
      check(nc_put_vara_longlong(ncid,ev,s2,n2,e)); check(nc_put_vara_float(ncid,fv,s3,nf,f.data())); check(nc_put_vara_short(ncid,qv,s3,nq,c.values.data()));
    }
  }
#endif
};
