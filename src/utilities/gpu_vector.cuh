/*
    Copyright 2017 Zheyong Fan and GPUMD development team
    This file is part of GPUMD.
    GPUMD is free software: you can redistribute it and/or modify
    it under the terms of the GNU Lesser General Public License as published by
    the Free Software Foundation, either version 3 of the License, or
    (at your option) any later version.
    GPUMD is distributed in the hope that it will be useful,
    but WITHOUT ANY WARRANTY; without even the implied warranty of
    MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
    GNU Lesser General Public License for more details.
    You should have received a copy of the GNU Lesser General Public License
    along with GPUMD.  If not, see <https://www.gnu.org/licenses/>.
*/

#pragma once

#include "error.cuh"
#include "gpu_macro.cuh"
#include <utility>

namespace
{
template <typename T>
void __global__ gpu_fill(const size_t size, const T value, T* data)
{
  const int i = blockDim.x * blockIdx.x + threadIdx.x;
  if (i < size)
    data[i] = value;
}
} // anonymous namespace

enum class Memory_Type {
  global = 0, // global memory, also called (linear) device memory
  managed     // managed memory, also called unified memory
};

template <typename T>
class GPU_Vector
{
public:
  // default constructor
  GPU_Vector()
  {
    size_ = 0;
    memory_ = 0;
    memory_type_ = Memory_Type::global;
    allocated_ = false;
    data_ = nullptr;
  }

  // only allocate memory
  GPU_Vector(const size_t size, const Memory_Type memory_type = Memory_Type::global)
  {
    allocated_ = false;
    resize(size, memory_type);
  }

  // allocate memory and initialize
  GPU_Vector(const size_t size, const T value, const Memory_Type memory_type = Memory_Type::global)
  {
    allocated_ = false;
    resize(size, value, memory_type);
  }

  // deallocate memory
  ~GPU_Vector()
  {
    if (allocated_) {
      CHECK(gpuFree(data_));
      allocated_ = false;
    }
  }

  // only allocate memory
  void resize(const size_t size, const Memory_Type memory_type = Memory_Type::global)
  {
    size_ = size;
    memory_ = size_ * sizeof(T);
    memory_type_ = memory_type;
    if (allocated_) {
      CHECK(gpuFree(data_));
      allocated_ = false;
    }
    if (memory_type_ == Memory_Type::global) {
      CHECK(gpuMalloc((void**)&data_, memory_));
      allocated_ = true;
    } else {
      CHECK(gpuMallocManaged((void**)&data_, memory_));
      allocated_ = true;
    }
  }

  // Allocate an optional fresh buffer without terminating on allocation failure.
  bool try_allocate(const size_t size)
  {
    if (allocated_ || size == 0 || size > size_t(-1) / sizeof(T)) return false;
    T* ptr = nullptr;
    const gpuError_t error = gpuMalloc((void**)&ptr, size * sizeof(T));
    if (error == gpuErrorMemoryAllocation) {
      gpuGetLastError();
      return false;
    }
    CHECK(error);
    data_ = ptr;
    size_ = size;
    memory_ = size * sizeof(T);
    memory_type_ = Memory_Type::global;
    allocated_ = true;
    return true;
  }

  void swap(GPU_Vector& other)
  {
    using std::swap;
    swap(size_, other.size_); swap(memory_, other.memory_); swap(memory_type_, other.memory_type_);
    swap(allocated_, other.allocated_); swap(data_, other.data_);
  }

  // allocate memory and initialize
  void resize(const size_t size, const T value, const Memory_Type memory_type = Memory_Type::global)
  {
    size_ = size;
    memory_ = size_ * sizeof(T);
    memory_type_ = memory_type;
    if (allocated_) {
      CHECK(gpuFree(data_));
      allocated_ = false;
    }
    if (memory_type == Memory_Type::global) {
      CHECK(gpuMalloc((void**)&data_, memory_));
      allocated_ = true;
    } else {
      CHECK(gpuMallocManaged((void**)&data_, memory_));
      allocated_ = true;
    }
    fill(value);
  }

  // copy data from host with the default size
  void copy_from_host(const T* h_data)
  {
    CHECK(gpuMemcpy(data_, h_data, memory_, gpuMemcpyHostToDevice));
  }

  // copy data from host with a given size
  void copy_from_host(const T* h_data, const size_t size)
  {
    const size_t memory = sizeof(T) * size;
    CHECK(gpuMemcpy(data_, h_data, memory, gpuMemcpyHostToDevice));
  }

  // copy data from host with a given size and a gpu offset
  void copy_from_host(const T* h_data, const size_t size, const int offset)
  {
    const size_t memory = sizeof(T) * size;
    CHECK(gpuMemcpy(data_ + offset, h_data, memory, gpuMemcpyHostToDevice));
  }

  // copy data from device with the default size
  void copy_from_device(const T* d_data)
  {
    CHECK(gpuMemcpy(data_, d_data, memory_, gpuMemcpyDeviceToDevice));
  }

  // copy data from device with a given size
  void copy_from_device(const T* d_data, const size_t size)
  {
    const size_t memory = sizeof(T) * size;
    CHECK(gpuMemcpy(data_, d_data, memory, gpuMemcpyDeviceToDevice));
  }

  // copy data to host with the default size
  void copy_to_host(T* h_data)
  {
    CHECK(gpuMemcpy(h_data, data_, memory_, gpuMemcpyDeviceToHost));
  }

  // copy data to host with a given size
  void copy_to_host(T* h_data, const size_t size)
  {
    const size_t memory = sizeof(T) * size;
    CHECK(gpuMemcpy(h_data, data_, memory, gpuMemcpyDeviceToHost));
  }

  // copy data to host with a given size and a gpu offset
  void copy_to_host(T* h_data, const size_t size, const int offset)
  {
    const size_t memory = sizeof(T) * size;
    CHECK(gpuMemcpy(h_data, data_ + offset, memory, gpuMemcpyDeviceToHost));
  }

  // copy data to device with the default size
  void copy_to_device(T* d_data)
  {
    CHECK(gpuMemcpy(d_data, data_, memory_, gpuMemcpyDeviceToDevice));
  }

  // copy data to device with a given size
  void copy_to_device(T* d_data, const size_t size)
  {
    const size_t memory = sizeof(T) * size;
    CHECK(gpuMemcpy(d_data, data_, memory, gpuMemcpyDeviceToDevice));
  }

  // give "value" to each element
  void fill(const T value)
  {
    if (memory_type_ == Memory_Type::global) {
      const int block_size = 128;
      const int grid_size = (size_ + block_size - 1) / block_size;
      gpu_fill<<<grid_size, block_size>>>(size_, value, data_);
      GPU_CHECK_KERNEL
    } else // managed (or unified) memory
    {
      for (int i = 0; i < size_; ++i)
        data_[i] = value;
    }
  }

  // the [] operator
  T& operator[](int index) { return data_[index]; }

  // some getters
  size_t size() const { return size_; }
  T const* data() const { return data_; }
  T* data() { return data_; }

private:
  bool allocated_;          // true for allocated memory
  size_t size_;             // number of elements
  size_t memory_;           // memory in bytes
  Memory_Type memory_type_; // global or unified memory
  T* data_;                 // data pointer
};
