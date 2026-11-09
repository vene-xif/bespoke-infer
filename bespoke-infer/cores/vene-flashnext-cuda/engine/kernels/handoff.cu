// GPU <-> CPU handoff probe (WORKPLAN 3.2, cuda LOG L-044): the GPU writes n floats into mapped host memory and
// raises a flag; a CPU thread answers into host memory; the stream waits on the answer flag (cuStreamWaitValue32)
// and a kernel reads the answer back.

// x -> host (mapped) buffer, then the flag (system-scope fence first). One block.
extern "C" __global__ void handoff_write(const float* __restrict__ x, float* __restrict__ host, volatile unsigned* flag,
                                         unsigned value, int n)
{
    for (int i = threadIdx.x; i < n; i += blockDim.x) host[i] = x[i];
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) *flag = value;
}

// host (mapped) answer -> y. One block.
extern "C" __global__ void handoff_read(const float* __restrict__ host, float* __restrict__ y, int n)
{
    for (int i = threadIdx.x; i < n; i += blockDim.x) y[i] = host[i];
}
