#pragma once

// The owner of each atom supplies its energy, charge and force. The first
// halo supplies reverse bond derivatives; the second completes its descriptors.
static __global__ void domain_moved(
  int N, double length, const double* x, const double* ref, const int* type, const int* type_ref, int* rebuild)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= N) return;
  double dx = x[i] - ref[i];
  dx -= nearbyint(dx / length) * length;
  if (!isfinite(dx) || fabs(dx) > 0.5 || type[i] != type_ref[i]) atomicExch(rebuild, 1);
}

template <typename T, bool Scatter>
static __global__ void domain_map(
  int N, int n, int components, const int* ids, const int* layer, const T* src,
  T* dst, bool add, bool include_halo, bool interleaved)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n || (Scatter && !include_halo && layer[i])) return;
  const int j = ids[i];
  const int stride = interleaved ? 3 : 1;
  for (int d = 0; d < components; ++d) {
    const size_t local = size_t(d/stride)*n*stride + i*stride + d%stride;
    const size_t global = size_t(d/stride)*N*stride + j*stride + d%stride;
    if (Scatter) {
      if (add) dst[global] += src[local];
      else dst[global] = src[local];
    } else dst[local] = src[global];
  }
}

struct InterfaceNEP_Charge::Domains {
  struct Rank {
    int device, n;
    bool staged;
    InterfaceNEP_Charge_Data data;
    ANN ann;
    NeighborManager neighbors;
    GPU_Vector<int> layer, type;
    GPU_Vector<int> owned_local;
    GPU_Vector<double> packed;
    GPU_Vector<double> position, force, virial, pe, reference, planes, coeff;
    GPU_Vector<float> mask, response;
    GPU_Vector<float4> real_values;
    GPU_Vector<int2> extrema;
    NEPPlaneFluxView view;
  };
  struct Map {
    GPU_Vector<int> ids, layer, owned_global;
    std::shared_ptr<Rank> rank;
  };
  int N, axis;
  double lengths[3];
  std::vector<std::unique_ptr<Map>> maps;
  GPU_Vector<double> reference, doubles;
  GPU_Vector<float> floats;
  GPU_Vector<int> rebuild, integers, type_reference;

  template<class T> static void ensure(GPU_Vector<T>& v, size_t n)
  {
    if (v.size() < n) v.resize(n);
  }

  bool moved(const Box& box, const double* pos, const int* type)
  {
    for (int d = 0; d < 3; ++d)
      if (lengths[d] != box.cpu_h[4*d]) return true;
    rebuild.fill(0);
    domain_moved<<<(N+127)/128,128>>>(N,lengths[axis],pos+axis*N,reference.data(),type,type_reference.data(),rebuild.data());
    GPU_CHECK_KERNEL
    int flag;
    rebuild.copy_to_host(&flag);
    return flag != 0;
  }

  Domains(InterfaceNEP_Charge& model, int count, int atoms, const Box& box, const double* pos, const int* type)
    : N(atoms), reference(N), rebuild(1), type_reference(N)
  {
    for (int d = 0; d < 3; ++d) lengths[d] = box.cpu_h[4*d];
    axis = int(std::max_element(lengths,lengths+3) - lengths);
    const double length = lengths[axis];
    const double cutoff = model.paramb.rc_radial;
    reference.copy_from_device(pos+axis*N);
    type_reference.copy_from_device(type);
    std::vector<double> x(N);
    reference.copy_to_host(x.data());
    for (auto& t : x) {
      if (!std::isfinite(t)) PRINT_INPUT_ERROR("Non-finite qNEP domain coordinate.");
      t -= floor(t/length)*length;
      if (t >= length || t < 0.0) t = 0.0; // Roundoff at a periodic image must leave an owner.
    }
    const auto& par = model.paramb;
    for (int r = 0; r < count; ++r) {
      const double lo = length*r/count, hi = r == count-1 ? length : length*(r+1)/count;
      std::vector<int> ids, layers;
      int owned = 0;
      // Keep local indices in global order to preserve neighbor reduction order.
      for (int j = 0; j < N; ++j) {
        const double distance = std::min(std::max(lo-x[j],x[j]-hi),
          std::min(x[j]+length-hi,lo+length-x[j]));
        const bool owner = x[j] >= lo && x[j] < hi;
        // Each endpoint may move 0.5 A before we regenerate the map.
        if (!owner && distance > 2*cutoff + 1.001) continue;
        ids.push_back(j);
        layers.push_back(owner ? 0 : distance <= cutoff + 1.001 ? 1 : 2);
        owned += owner;
      }
      if (!owned) continue;
      const size_t n = ids.size();
      maps.emplace_back(new Map);
      auto& m = *maps.back();
      m.ids.resize(n);
      m.ids.copy_from_host(ids.data());
      m.layer.resize(n);
      m.layer.copy_from_host(layers.data());
      std::vector<int> owned_global, owned_local;
      if (r != 0) {
        for (int i = 0; i < int(n); ++i) if (layers[i] == 0) {
          owned_local.push_back(i);
          owned_global.push_back(ids[i]);
        }
        m.owned_global.resize(owned);
        m.owned_global.copy_from_host(owned_global.data());
      }
#ifdef GPUMD_TEST_DOMAINS
      const int device = 0;
#else
      const int device = r;
#endif
      CHECK(gpuSetDevice(device));
      m.rank.reset(new Rank, [](Rank* w) {
        CHECK(gpuSetDevice(w->device));
        delete w;
        CHECK(gpuSetDevice(0));
      });
      auto& w = *m.rank;
      w.device = device;
      w.staged = r != 0;
      if (w.staged) {
        w.owned_local.resize(owned);
        w.owned_local.copy_from_host(owned_local.data());
        w.packed.resize(9ull*owned);
      }
      w.n = int(n);
      w.layer.resize(n);
      w.layer.copy_from_host(layers.data());
      w.type.resize(n);
      w.position.resize(3*n);
      w.pe.resize(n);
      w.force.resize(3*n);
      w.virial.resize(9*n);
      w.neighbors.initialize(cutoff, w.n, par.MN_radial);
      auto& a = w.data;
      w.ann = model.annmb;
      const size_t np = model.nep_data.parameters.size();
      const size_t nd = model.nep_data.descriptor_parameters_type_pair.size();
      a.parameters.resize(np);
      a.descriptor_parameters_type_pair.resize(nd);
      ProbeDevice::copy(a.parameters.data(),device,model.nep_data.parameters.data(),0,np*sizeof(float));
      ProbeDevice::copy(a.descriptor_parameters_type_pair.data(),device,
        model.nep_data.descriptor_parameters_type_pair.data(),0,nd*sizeof(float));
      model.update_potential(a.parameters.data(),w.ann);
      w.ann.c_type_pair = a.descriptor_parameters_type_pair.data();
      w.ann.q_scaler = a.parameters.data()+w.ann.num_para;
      a.charge.resize(n);
      a.D_real.resize(n);
      a.charge_derivative.resize(size_t(n)*w.ann.dim);
      a.Fp.resize(size_t(n)*w.ann.dim);
      a.NN_radial.resize(n);
      a.NL_radial.resize(size_t(n)*par.MN_radial);
      a.NN_angular.resize(n);
      a.NL_angular.resize(size_t(n)*par.MN_angular);
      a.f12x.resize(size_t(n)*par.MN_angular);
      a.f12y.resize(size_t(n)*par.MN_angular);
      a.f12z.resize(size_t(n)*par.MN_angular);
      a.sum_fxyz.resize(size_t(n)*(par.n_max_angular+1)*((par.L_max+1)*(par.L_max+1)-1));
      CHECK(gpuSetDevice(0));
    }
  }

  template<class T> void transfer(Map& m, GPU_Vector<T>& scratch, T* local, const T* src,
    int components, T* dst = nullptr, bool add = true, bool coefficient = false)
  {
    auto& w = *m.rank;
    // Bond coefficients include contributions to halo targets. All other
    // returned rows are unique to the owner and need no halo payload.
    const bool compact = dst && w.staged && !coefficient;
    const int rows = compact ? int(w.owned_local.size()) : w.n;
    const size_t size = size_t(rows)*components;
    CHECK(gpuSetDevice(0));
    if (w.staged) ensure(scratch,size);
    if (dst) {
      const T* data = local;
      if (compact) {
        CHECK(gpuSetDevice(w.device));
        T* packed = reinterpret_cast<T*>(w.packed.data());
        domain_map<T,false><<<(rows+127)/128,128>>>(w.n,rows,components,
          w.owned_local.data(),nullptr,local,packed,false,false,false);
        GPU_CHECK_KERNEL
        local = packed;
        CHECK(gpuSetDevice(0));
      }
      if (w.staged) {
        ProbeDevice::copy(scratch.data(),0,local,w.device,size*sizeof(T));
        data = scratch.data();
      }
      domain_map<T,true><<<(rows+127)/128,128>>>(N,rows,components,
        compact ? m.owned_global.data() : m.ids.data(),m.layer.data(),
        data,dst,add,compact || coefficient,coefficient);
      GPU_CHECK_KERNEL
    } else {
      domain_map<T,false><<<(w.n+127)/128,128>>>(N,w.n,components,m.ids.data(),nullptr,
        src,w.staged ? scratch.data() : local,false,false,false);
      GPU_CHECK_KERNEL
      if (w.staged) ProbeDevice::copy(local,w.device,scratch.data(),0,size*sizeof(T));
    }
  }
};

static __global__ void domain_mask_sources(NEPPlaneFluxView view, int prefix, const float* q, float* mask)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < view.atom_count) mask[i] = prefix_weight(view, prefix, i) * q[i];
}
void InterfaceNEP_Charge::domain_real_space(Box& box,
  GPU_Vector<float>& D, GPU_Vector<double>& force, bool probe, int prefix)
{
  auto& dom = *domains;
  if (!probe) for (auto& map : dom.maps) {
    auto& w = *map->rank;
    dom.transfer(*map, dom.floats, w.data.charge.data(), nep_data.charge.data(), 1);
  }
  for (auto& map : dom.maps) {
    auto& w = *map->rank;
    auto& a = w.data;
    CHECK(gpuSetDevice(w.device));
    if (probe) {
      Domains::ensure(w.mask, w.n);
      domain_mask_sources<<<(w.n+127)/128,128>>>(w.view,prefix,a.charge.data(),w.mask.data());
      GPU_CHECK_KERNEL
    }
    w.force.fill(0.0);
    a.D_real.fill(0.0f);
    const int n = w.n;
    const double* x = w.position.data();
    if (flux.enabled && !probe) {
      Domains::ensure(w.real_values, n);
      Domains::ensure(w.extrema, n);
    }
    double* f = w.force.data();
    auto run = [&](auto is_probe) {
      find_force_charge_real_space<decltype(is_probe)::value><<<(n+63)/64,64>>>(
        n,charge_para,0,n,box,a.NN_radial.data(),a.NL_radial.data(),
        probe ? w.mask.data() : a.charge.data(),x,x+n,x+2*n,f,f+n,f+2*n,w.virial.data(),
        w.pe.data(),a.D_real.data(),probe ? a.charge.data() : nullptr,w.layer.data(),
        w.view, prefix, flux.enabled ? w.real_values.data() : nullptr, w.extrema.data());
      GPU_CHECK_KERNEL
    };
    if (probe) run(std::true_type{});
    else run(std::false_type{});
  }
  for (auto& map : dom.maps) {
    auto& w = *map->rank;
    dom.transfer(*map,dom.floats,w.data.D_real.data(),D.data(),1,D.data());
    dom.transfer(*map,dom.doubles,w.force.data(),force.data(),3,force.data());
  }
}

void InterfaceNEP_Charge::compute_domains(Box& box, const GPU_Vector<int>& type,
  const GPU_Vector<double>& position, GPU_Vector<double>& pe,
  GPU_Vector<double>& force, GPU_Vector<double>& virial)
{
  if (!box.is_orthogonal) PRINT_INPUT_ERROR("Distributed qNEP requires an orthogonal periodic box.");
  const int N = int(type.size());
  if (!domains || domains->moved(box,position.data(),type.data())) {
    domains.reset();
    domains = std::make_shared<Domains>(*this,domain_devices_,N,box,position.data(),type.data());
    for (auto& map : domains->maps)
      domains->transfer(*map,domains->integers,map->rank->type.data(),type.data(),1);
  }
  auto& dom = *domains;
  for (auto& map : dom.maps)
    dom.transfer(*map,dom.doubles,map->rank->position.data(),position.data(),3);
  for (auto& map : dom.maps) {
    auto& w = *map->rank;
    CHECK(gpuSetDevice(w.device));
    const int n = w.n, blocks = (n+63)/64;
    auto& a = w.data;
    const double* x = w.position.data();
    w.pe.fill(0.0);
    w.virial.fill(0.0);
    w.neighbors.update(box,w.type,w.position);
    find_neighbor_list_large_box<<<blocks,64>>>(paramb,n,0,n,box,w.type.data(),x,x+n,x+2*n,
      w.neighbors.get_candidate_NN().data(),w.neighbors.get_candidate_NL().data(),
      a.NN_radial.data(),a.NL_radial.data(),a.NN_angular.data(),a.NL_angular.data(),
      a.NL_radial.size()/size_t(n),a.NL_angular.size()/size_t(n));
    GPU_CHECK_KERNEL
    find_descriptor<<<blocks,64>>>(paramb,w.ann,n,0,n,box,a.NN_radial.data(),a.NL_radial.data(),
      a.NN_angular.data(),a.NL_angular.data(),w.type.data(),x,x+n,x+2*n,w.pe.data(),a.Fp.data(),
      a.charge.data(),a.charge_derivative.data(),w.virial.data(),a.sum_fxyz.data(),w.layer.data());
    GPU_CHECK_KERNEL
  }
  for (auto& map : dom.maps) {
    CHECK(gpuSetDevice(map->rank->device));
    dom.transfer(*map,dom.floats,map->rank->data.charge.data(),nep_data.charge.data(),1,
      nep_data.charge.data(),false);
  }

  // Neutrality and the projected derivative are global, including for SHC probes.
  zero_total_charge<<<1,1024>>>(N,nep_data.charge.data());
  GPU_CHECK_KERNEL
  if (use_pppm)
    pppm.find_force(N,0,N,box,nep_data.charge,position,nep_data.D_real,force,virial,pe);
  else
    ewald.find_force(N,0,N,box.cpu_h,nep_data.charge,position,nep_data.D_real,force,virial,pe);
  if (flux.enabled) {
    const size_t P = flux.plane_count;
    for (auto& map : dom.maps) {
      auto& w = *map->rank;
      CHECK(gpuSetDevice(w.device));
      Domains::ensure(w.coeff,3*P*w.n);
      Domains::ensure(w.response,P*w.n);
      if (w.view.reference_positions == nullptr) {
        w.reference.resize(w.n);
        w.planes.resize(P);
        dom.transfer(*map,dom.doubles,w.reference.data(),
          flux.reference_positions+size_t(flux.axis)*N,1);
        ProbeDevice::copy(w.planes.data(),w.device,flux.plane_positions,0,P*sizeof(double));
      }
      w.view = {};
      w.view.atom_count = w.n;
      w.view.plane_count = int(P);
      // The local view stores only coordinates normal to the sampling planes.
      w.view.axis = 0;
      w.view.box_lengths[0] = flux.box_lengths[flux.axis];
      w.view.reference_positions = w.reference.data();
      w.view.plane_positions = w.planes.data();
      w.view.coefficients = w.coeff.data();
    }
    CHECK(gpuSetDevice(0));
  }
  if (paramb.charge_mode == 1)
    domain_real_space(box,nep_data.D_real,force,false,0);
  if (flux.enabled) Domains::ensure(full_D,N);
  zero_mean_D_real<<<1,1024>>>(N,nep_data.D_real.data(),flux.enabled ? full_D.data() : nullptr);
  GPU_CHECK_KERNEL
  if (flux.enabled) prepare_plane_flux(box,position,force);
  for (auto& map : dom.maps) {
    auto& w = *map->rank;
    dom.transfer(*map,dom.floats,w.data.D_real.data(),nep_data.D_real.data(),1);
    if (flux.enabled) dom.transfer(*map,dom.floats,w.response.data(),response.data(),flux.plane_count);
  }
  for (auto& map : dom.maps) {
    auto& w = *map->rank;
    CHECK(gpuSetDevice(w.device));
    auto& a = w.data;
    const int n = w.n, blocks = (n+63)/64;
    const double* x = w.position.data();
    w.force.fill(0.0);
    if (flux.enabled) w.coeff.fill(0.0);
    double* f = w.force.data();
    auto finish = [&](auto capture) {
      constexpr bool C = decltype(capture)::value;
      const float* resp = C ? w.response.data() : nullptr;
      find_force_radial<C,false><<<blocks,64>>>(paramb,w.ann,n,0,n,box,a.NN_radial.data(),
        a.NL_radial.data(),w.type.data(),x,x+n,x+2*n,a.Fp.data(),a.charge_derivative.data(),
        a.D_real.data(),f,f+n,f+2*n,w.virial.data(),w.view,resp,w.layer.data());
      GPU_CHECK_KERNEL
      find_partial_force_angular<C,false><<<blocks,64>>>(paramb,w.ann,n,0,n,box,a.NN_angular.data(),
        a.NL_angular.data(),w.type.data(),x,x+n,x+2*n,a.Fp.data(),a.charge_derivative.data(),
        a.D_real.data(),a.sum_fxyz.data(),a.f12x.data(),a.f12y.data(),a.f12z.data(),w.view,resp,w.layer.data());
      GPU_CHECK_KERNEL
      find_domain_angular_properties(box,a.NN_angular.data(),a.NL_angular.data(),a.f12x.data(),
        a.f12y.data(),a.f12z.data(),w.position,w.force,w.virial,w.layer.data());
      if (zbl.enabled) {
        find_force_ZBL<C,false><<<blocks,64>>>(paramb,n,zbl,0,n,box,a.NN_angular.data(),
          a.NL_angular.data(),w.type.data(),x,x+n,x+2*n,f,f+n,f+2*n,w.virial.data(),
          w.pe.data(),w.view,w.layer.data());
        GPU_CHECK_KERNEL
      }
    };
    if (flux.enabled) finish(std::true_type{});
    else finish(std::false_type{});
  }
  for (auto& map : dom.maps) {
    auto& w = *map->rank;
    dom.transfer(*map,dom.doubles,w.force.data(),force.data(),3,force.data());
    dom.transfer(*map,dom.doubles,w.virial.data(),virial.data(),9,virial.data());
    dom.transfer(*map,dom.doubles,w.pe.data(),pe.data(),1,pe.data());
    // Each owned center may contribute to a target on either side of the cut.
    if (flux.enabled) dom.transfer(*map,dom.doubles,w.coeff.data(),flux.coefficients,
      3*flux.plane_count,flux.coefficients,true,true);
  }
}
