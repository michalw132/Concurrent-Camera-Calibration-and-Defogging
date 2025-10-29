#include <stdio.h>

// Babystep example CUDA program taken from: https://www.youtube.com/watch?v=pPStdjuYzSI&list=LL&index=1
// Will not be present in final draft of codebase, present as proof of work and understanding of CUDA

//Sample usage:
// nvcc testCUDA.cu -o testCUDA
// testCUDA.outa
// final sum should be 65536

// __global__ is used to define a function/CUDA kernel that runs on the GPU, but, it is called by the CPU
__global__ void add(int* a, int* b, int* c) {
    int i = threadIdx.x + blockDim.x * blockIdx.x;
    c[i] = a[i] + b[i];
}

// __managed__ is used to tell CUDA that the this data can be accessed from CPU and GPU
// no need for manual data copying
__managed__ int vector_a[256], vector_b[256], vector_c[256];

// No CUDA prefix so is being ran by CPU
int main() {
    for (int i = 0; i < 256; i++) {
        vector_a[i] = i;
        vector_b[i] = 256 - i;
    }

    //<<< blocks, threads per block >>>
    // will be vital for optimising in the future
    add<<<1, 256>>>(vector_a, vector_b, vector_c);
    cudaDeviceSynchronize(); //pauses excecution of code until it is done on GPU

    int resultSum = 0;
    for (int i = 0; i < 256; i++) {
        resultSum += vector_c[i];
    }

    printf("Hi Mom! I added vectors add on GPU\n");
    printf("Result: sum = %d\n", resultSum);
}
