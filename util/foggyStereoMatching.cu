#include <cuda_runtime.h>
#include <device_launch_parameters.h>
#include <opencv2/opencv.hpp>
#include <stdint.h>
#include <stdio.h>
#include <math.h>

#include "foggyStereoMatching.cuh"
#include "defog/log.cuh"

// Config parameters, will likely have to tweak these
constexpr int CENSUS_WIN = 7;
constexpr int MAX_DISP = 32; // 64 for better quality
constexpr int SUPPORT_WIN = 5; // Adaptive support window size, reduce to 3 if perfomance still poor
constexpr int MAX_OUTER_ITER = 10; // Don't go any lower than 10
constexpr int MAX_INNER_ITER = 10;

// Cost aggregation parameters
constexpr float GAMMA_SIMILARITY = 5.0f;
constexpr float GAMMA_PROXIMITY = 7.5f;

// Optimization parameters
constexpr float LAMBDA_D = 0.4f;
constexpr float LAMBDA_S = 1.0f;
constexpr float LAMBDA_T = 0.001f;
constexpr float BETA = 0.001f;


__global__ void censusKernel(const uint8_t* img, uint64_t* census, int w, int h)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;

    int r = CENSUS_WIN / 2;
    uint8_t center = img[y * w + x];
    uint64_t bits = 0;
    int idx = 0;

    for (int dy = -r; dy <= r; dy++) {
        for (int dx = -r; dx <= r; dx++) {
            if (dx == 0 && dy == 0) continue;
            int xx = min(max(x + dx, 0), w - 1);
            int yy = min(max(y + dy, 0), h - 1);
            bits |= ((img[yy * w + xx] < center) ? 1ULL : 0ULL) << idx++;
        }
    }
    census[y * w + x] = bits;
}

__device__ inline float3 rgb2lab(uint8_t r, uint8_t g, uint8_t b)
{
    // RGB to LAB conversion
    float fr = r / 255.0f;
    float fg = g / 255.0f;
    float fb = b / 255.0f;
    
    // Approximate LAB, simplified for sake of performance
    float L = 0.299f * fr + 0.587f * fg + 0.114f * fb;
    float a = 0.5f * (fr - fg);
    float b_val = 0.5f * ((fr + fg) / 2.0f - fb);
    
    return make_float3(L * 100.0f, a * 100.0f, b_val * 100.0f);
}

// Compute adaptive support weight for a pixel pair
__device__ inline float computeWeight(float3 c1, float3 c2, int dx, int dy, 
                                      float gamma_sim, float gamma_prox)
{
    // Color similarity
    float dc = sqrtf((c1.x - c2.x) * (c1.x - c2.x) + 
                     (c1.y - c2.y) * (c1.y - c2.y) + 
                     (c1.z - c2.z) * (c1.z - c2.z));
    
    // Spatial proximity
    float dp = sqrtf((float)(dx * dx + dy * dy));
    
    return expf(-dc / gamma_sim - dp / gamma_prox);
}

// Aggregate cost with adaptive support weights
// I may have to switch to adaptive weights with box filter for better performance
__global__ void aggregateCostKernelSlice(const uint8_t* cost_raw,
                                         const uint8_t* left_gray,
                                         const uint8_t* right_gray,
                                         float* cost_agg,
                                         int w, int h, int max_disp, int d,
                                         float gamma_sim, float gamma_prox,
                                         int win_size)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;

    int r = win_size / 2;
    int xr = x - d;
    if (xr < 0) {
        cost_agg[(y * w + x) * (max_disp + 1) + d] = 64.0f;
        return;
    }

    float center_l = left_gray[y * w + x]  / 255.0f;
    float center_r = right_gray[y * w + xr] / 255.0f;
    float sum_cost = 0.0f, sum_weight = 0.0f;

    for (int dy = -r; dy <= r; dy++) {
        for (int dx = -r; dx <= r; dx++) {
            int xl  = min(max(x + dx,  0), w - 1);
            int yl  = min(max(y + dy,  0), h - 1);
            int xrw = min(max(xr + dx, 0), w - 1);

            float pl = left_gray[yl * w + xl]  / 255.0f;
            float pr = right_gray[yl * w + xrw] / 255.0f;
            float dp = sqrtf((float)(dx * dx + dy * dy));

            float wl = expf(-fabsf(pl - center_l) / gamma_sim - dp / gamma_prox);
            float wr = expf(-fabsf(pr - center_r) / gamma_sim - dp / gamma_prox);

            uint8_t c = cost_raw[(yl * w + xl) * (max_disp + 1) + d];
            sum_cost   += wl * wr * c;
            sum_weight += wl * wr;
        }
    }

    cost_agg[(y * w + x) * (max_disp + 1) + d] = sum_cost / (sum_weight + 1e-6f);
}


__global__ void costVolumeKernel(const uint64_t* left, const uint64_t* right,
                                 uint8_t* cost, int w, int h, int max_disp)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;

    int idx = y * w + x;
    uint64_t lc = left[idx];

    for (int d = 0; d <= max_disp; d++) {
        int xr = x - d;
        uint8_t hdist;

        if (xr >= 0) {
            uint64_t rc = right[y * w + xr];
            hdist = __popcll(lc ^ rc);
        } else {
            hdist = 64; // max census distance
        }

        cost[idx * (max_disp + 1) + d] = hdist;
    }
}

// Winner takes all
__global__ void wtaKernel(const float* cost, float* disp, int w, int h, int max_disp)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;

    float best = 1e9f;
    int best_d = 0;

    for (int d = 0; d <= max_disp; d++) {
        float c = cost[(y * w + x) * (max_disp + 1) + d];
        if (c < best) {
            best = c;
            best_d = d;
        }
    }
    

    float d_subpix = (float)best_d;
    if (best_d > 0 && best_d < max_disp) {
        float c_prev = cost[(y * w + x) * (max_disp + 1) + best_d - 1];
        float c_curr = cost[(y * w + x) * (max_disp + 1) + best_d];
        float c_next = cost[(y * w + x) * (max_disp + 1) + best_d + 1];
        
        float denom = 2.0f * (c_prev - 2.0f * c_curr + c_next);
        if (fabsf(denom) > 1e-6f) {
            float offset = (c_prev - c_next) / denom;
            d_subpix = (float)best_d + offset;
            d_subpix = fminf(fmaxf(d_subpix, 0.0f), (float)max_disp);
        }
    }
    
    disp[y * w + x] = d_subpix / float(max_disp);
}

__global__ void computeConfidenceWeights(const float* cost, float* weights,
                                         int w, int h, int max_disp)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;

    // Find minimum cost and its index
    float min_val = 1e9f;
    int min_idx = 0;
    
    for (int d = 0; d <= max_disp; d++) {
        float c = cost[(y * w + x) * (max_disp + 1) + d];
        if (c < min_val) {
            min_val = c;
            min_idx = d;
        }
    }
    
    // Find second minimum (excluding neighbors of minimum)
    float second_min = 1e9f;
    for (int d = 0; d <= max_disp; d++) {
        if (abs(d - min_idx) <= 2) continue; // Skip neighbors
        float c = cost[(y * w + x) * (max_disp + 1) + d];
        if (c < second_min) {
            second_min = c;
        }
    }
    
    // Compute confidence weight
    float ratio = second_min / (min_val + 1e-6f);
    float weight = fminf(1.0f, fmaxf(0.003f, ratio - 1.15f));
    weights[y * w + x] = weight;
}


__device__ inline float2 grad(const float* u, int x, int y, int w, int h)
{
    float ux = (x + 1 < w) ? u[y * w + x + 1] - u[y * w + x] : 0.0f;
    float uy = (y + 1 < h) ? u[(y + 1) * w + x] - u[y * w + x] : 0.0f;
    return make_float2(ux, uy);
}

__device__ inline float div(const float2* p, int x, int y, int w, int h)
{
    float dx = p[y * w + x].x - ((x > 0) ? p[y * w + x - 1].x : 0.0f);
    float dy = p[y * w + x].y - ((y > 0) ? p[(y - 1) * w + x].y : 0.0f);
    return dx + dy;
}

__global__ void pdhgPrimalKernel(float* u, const float* a, const float* L,
                                 const float2* p, const float2* r,
                                 const float* weights, float theta,
                                 int w, int h, float tau)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;

    int idx = y * w + x;
    
    // Compute divergence of p and r
    float div_p = div(p, x, y, w, h);
    float div_r = div(r, x, y, w, h);
    
    float grad_term = L[idx] + weights[idx] * (u[idx] - a[idx]) / theta;
    float new_u = u[idx] - tau * (grad_term + div_p + div_r);
    
    // Project to [0, 1]
    u[idx] = fminf(1.0f, fmaxf(0.0f, new_u));
}

__global__ void pdhgDualKernel(const float* u, float2* p, float2* r,
                               int w, int h, float sigma, 
                               float lambda_s, float lambda_t)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;

    int idx = y * w + x;
    
    // Gradient of u
    float2 g = grad(u, x, y, w, h);
    
    // Dual update for p
    float2 p_new;
    p_new.x = p[idx].x + sigma * g.x;
    p_new.y = p[idx].y + sigma * g.y;
    
    float norm_p = sqrtf(p_new.x * p_new.x + p_new.y * p_new.y);
    if (norm_p > lambda_s) {
        p_new.x *= lambda_s / norm_p;
        p_new.y *= lambda_s / norm_p;
    }
    p[idx] = p_new;
    
    float2 r_new;
    r_new.x = r[idx].x + sigma * g.x;
    r_new.y = r[idx].y + sigma * g.y;
    
    r_new.x = fminf(lambda_t, fmaxf(-lambda_t, r_new.x));
    r_new.y = fminf(lambda_t, fmaxf(-lambda_t, r_new.y));
    r[idx] = r_new;
}

__global__ void pointwiseSearchKernel(const float* u, const float* cost,
                                      const float* L, const float* weights,
                                      float* a, float theta, float lambda_d,
                                      int w, int h, int max_disp)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;

    int idx = y * w + x;
    float min_cost = 1e9f;
    int best_d = 0;
    
    for (int d = 0; d <= max_disp; d++) {
        float a_val = (float)d / (float)max_disp;
        float diff = u[idx] - a_val;
        
        float total_cost = lambda_d * weights[idx] * cost[idx * (max_disp + 1) + d]
                         + weights[idx] * diff * diff / (2.0f * theta)
                         + L[idx] * diff;
        
        if (total_cost < min_cost) {
            min_cost = total_cost;
            best_d = d;
        }
    }
    
    // Subpixel refinement
    float a_subpix = (float)best_d;
    if (best_d > 0 && best_d < max_disp) {
        float a_prev = (float)(best_d - 1) / (float)max_disp;
        float a_curr = (float)best_d / (float)max_disp;
        float a_next = (float)(best_d + 1) / (float)max_disp;
        
        float c_prev = lambda_d * weights[idx] * cost[idx * (max_disp + 1) + best_d - 1]
                     + weights[idx] * (u[idx] - a_prev) * (u[idx] - a_prev) / (2.0f * theta)
                     + L[idx] * (u[idx] - a_prev);
        
        float c_curr = lambda_d * weights[idx] * cost[idx * (max_disp + 1) + best_d]
                     + weights[idx] * (u[idx] - a_curr) * (u[idx] - a_curr) / (2.0f * theta)
                     + L[idx] * (u[idx] - a_curr);
        
        float c_next = lambda_d * weights[idx] * cost[idx * (max_disp + 1) + best_d + 1]
                     + weights[idx] * (u[idx] - a_next) * (u[idx] - a_next) / (2.0f * theta)
                     + L[idx] * (u[idx] - a_next);
        
        float denom = 2.0f * (c_prev - 2.0f * c_curr + c_next);
        if (fabsf(denom) > 1e-6f) {
            float offset = (c_prev - c_next) / denom;
            a_subpix = (float)best_d + offset;
            a_subpix = fminf(fmaxf(a_subpix, 0.0f), (float)max_disp);
        }
    }
    
    a[idx] = a_subpix / (float)max_disp;
}

__global__ void updateLagrangeKernel(float* L, const float* u, const float* a,
                                     const float* weights, float theta,
                                     int w, int h)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;

    int idx = y * w + x;
    L[idx] = L[idx] + weights[idx] * (u[idx] - a[idx]) / theta / 2.0f;
}


__global__ void disparityPostProcessKernel(float* disp, int w, int h, int max_disp)
{
    int y = blockIdx.x * blockDim.x + threadIdx.x;
    if (y >= h) return;

    int rowStart = y * w;

    float max_val = disp[rowStart];
    int max_ind = 0;

    int limit = min(w, max_disp + 1);

    // find max in first max_disp+1 columns
    for (int x = 0; x < limit; x++) {
        float v = disp[rowStart + x];
        if (v > max_val) {
            max_val = v;
            max_ind = x;
        }
    }

    // fill prefix with max_val
    for (int x = 0; x < max_ind; x++) {
        disp[rowStart + x] = max_val;
    }
}


// Main function
void foggyStereo(const cv::Mat& left, const cv::Mat& right, cv::Mat& disp, cv::Mat& weightsOut) //weights out for smaller functions step
{
    int w = left.cols;
    int h = left.rows;
    size_t imgSize = w * h;

    // Convert to color if needed for adaptive weights
    cv::Mat leftColor, rightColor;
    if (left.channels() == 1) {
        cv::cvtColor(left, leftColor, cv::COLOR_GRAY2BGR);
        cv::cvtColor(right, rightColor, cv::COLOR_GRAY2BGR);
    } else {
        leftColor = left;
        rightColor = right;
    }
    
    cv::Mat leftGray, rightGray;
    if (left.channels() == 3) {
        cv::cvtColor(left, leftGray, cv::COLOR_BGR2GRAY);
        cv::cvtColor(right, rightGray, cv::COLOR_BGR2GRAY);
    } else {
        leftGray = left;
        rightGray = right;
    }

    // Allocate device memory
    uint8_t *d_l_gray, *d_r_gray, *d_l_color, *d_r_color;
    uint64_t *d_lc, *d_rc;
    uint8_t *d_cost_raw;
    float *d_cost_agg;
    float *d_u, *d_a, *d_L, *d_weights;
    float2 *d_p, *d_r;

    CHECK_CUDA(cudaMalloc(&d_l_gray, imgSize));
    CHECK_CUDA(cudaMalloc(&d_r_gray, imgSize));
    CHECK_CUDA(cudaMalloc(&d_l_color, imgSize * 3));
    CHECK_CUDA(cudaMalloc(&d_r_color, imgSize * 3));
    CHECK_CUDA(cudaMalloc(&d_lc, imgSize * sizeof(uint64_t)));
    CHECK_CUDA(cudaMalloc(&d_rc, imgSize * sizeof(uint64_t)));
    CHECK_CUDA(cudaMalloc(&d_cost_raw, imgSize * (MAX_DISP + 1)));
    CHECK_CUDA(cudaMalloc(&d_cost_agg, imgSize * (MAX_DISP + 1) * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_u, imgSize * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_a, imgSize * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_L, imgSize * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_weights, imgSize * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_p, imgSize * sizeof(float2)));
    CHECK_CUDA(cudaMalloc(&d_r, imgSize * sizeof(float2)));

    // Copy input data
    CHECK_CUDA(cudaMemcpy(d_l_gray, leftGray.data, imgSize, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_r_gray, rightGray.data, imgSize, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_l_color, leftColor.data, imgSize * 3, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_r_color, rightColor.data, imgSize * 3, cudaMemcpyHostToDevice));
    
    // Initialize arrays
    CHECK_CUDA(cudaMemset(d_L, 0, imgSize * sizeof(float)));
    CHECK_CUDA(cudaMemset(d_p, 0, imgSize * sizeof(float2)));
    CHECK_CUDA(cudaMemset(d_r, 0, imgSize * sizeof(float2)));

    dim3 bs(16, 16);
    dim3 gs((w + 15) / 16, (h + 15) / 16);

    // Step 1: Census transform
    censusKernel<<<gs, bs>>>(d_l_gray, d_lc, w, h);
    censusKernel<<<gs, bs>>>(d_r_gray, d_rc, w, h);

    // Step 2: Compute raw cost volume
    costVolumeKernel<<<gs, bs>>>(d_lc, d_rc, d_cost_raw, w, h, MAX_DISP);

    // Step 3: Aggregate costs
    for (int d = 0; d <= MAX_DISP; d++) {
        aggregateCostKernelSlice<<<gs, bs>>>(d_cost_raw, d_l_gray, d_r_gray, d_cost_agg,
                                            w, h, MAX_DISP, d,
                                            GAMMA_SIMILARITY, GAMMA_PROXIMITY, SUPPORT_WIN);
    }
    CHECK_CUDA(cudaDeviceSynchronize());

    // Step 4: Winner-takes-all
    wtaKernel<<<gs, bs>>>(d_cost_agg, d_a, w, h, MAX_DISP);
    
    // Initialize u = a
    CHECK_CUDA(cudaMemcpy(d_u, d_a, imgSize * sizeof(float), cudaMemcpyDeviceToDevice));

    // Step 5: Compute confidence weights
    computeConfidenceWeights<<<gs, bs>>>(d_cost_agg, d_weights, w, h, MAX_DISP);

    // Step 6: Iterative refinement
    float theta = 1.0f;
    
    // Compute step sizes
    float sigma = 0.1f;  
    float tau = 0.2f;

    for (int n = 0; n < MAX_OUTER_ITER; n++) {
        for (int inner = 0; inner < MAX_INNER_ITER; inner++) {
            pdhgPrimalKernel<<<gs, bs>>>(d_u, d_a, d_L, d_p, d_r, d_weights, theta, w, h, tau);
            pdhgDualKernel<<<gs, bs>>>(d_u, d_p, d_r, w, h, sigma, LAMBDA_S, LAMBDA_T);
            
            // if (inner % 10 == 9)
            //     CHECK_CUDA(cudaDeviceSynchronize()); // reset watchdog
        }
        
        // Pointwise search
        pointwiseSearchKernel<<<gs, bs>>>(d_u, d_cost_agg, d_L, d_weights, d_a,
                                          theta, LAMBDA_D, w, h, MAX_DISP);
        
        // Update Lagrange multiplier
        updateLagrangeKernel<<<gs, bs>>>(d_L, d_u, d_a, d_weights, theta, w, h);
        
        // Update theta
        theta = theta * (1.0f - BETA * (float)n);
    }

    int threads = 128;
    int blocks = (h + threads - 1) / threads;

    disparityPostProcessKernel<<<blocks, threads>>>(
        d_u, w, h, MAX_DISP);

    CHECK_CUDA(cudaDeviceSynchronize());

    disp.create(h, w, CV_32F);
    CHECK_CUDA(cudaMemcpy(disp.data, d_u, imgSize * sizeof(float), cudaMemcpyDeviceToHost));

    weightsOut.create(h, w, CV_32F);
    CHECK_CUDA(cudaMemcpy(weightsOut.data, d_weights,
                      imgSize*sizeof(float),
                      cudaMemcpyDeviceToHost));

    // Scale to actual disparity range
    disp *= MAX_DISP;

    // Cleanup
    cudaFree(d_l_gray); cudaFree(d_r_gray);
    cudaFree(d_l_color); cudaFree(d_r_color);
    cudaFree(d_lc); cudaFree(d_rc);
    cudaFree(d_cost_raw); cudaFree(d_cost_agg);
    cudaFree(d_u); cudaFree(d_a); cudaFree(d_L);
    cudaFree(d_weights); cudaFree(d_p); cudaFree(d_r);
}

// Video processing
int foggyStereoMatchingVideo(const std::string& leftVideoPath,
                             const std::string& rightVideoPath,
                             const std::string& outputPath,
                             int maxDisparity,
                             bool visualize)
{
    auto startTime = std::chrono::high_resolution_clock::now();
    cv::VideoCapture capL(leftVideoPath);
    cv::VideoCapture capR(rightVideoPath);

    if (!capL.isOpened() || !capR.isOpened()) {
        std::cerr << "Failed to open stereo videos\n";
        return -1;
    }

    int w = (int)capL.get(cv::CAP_PROP_FRAME_WIDTH);
    int h = (int)capL.get(cv::CAP_PROP_FRAME_HEIGHT);
    double fps = capL.get(cv::CAP_PROP_FPS);

    cv::VideoWriter writer(
        outputPath,
        cv::VideoWriter::fourcc('m', 'p', '4', 'v'),
        fps,
        cv::Size(w/2, h/2),
        // originally cv::Size(w, h),
        false
    );

    cv::VideoWriter weightWriter(
        "../test/testData/output_weights.mp4",
        cv::VideoWriter::fourcc('m','p','4','v'),
        fps,
        cv::Size(w/2, h/2),
        false
    );

    if (!writer.isOpened()) {
        std::cerr << "Failed to open output video\n";
        return -2;
    }

    cv::Mat frameL, frameR, disp, weights;
    int frameCount = 0;

    while (true) {
        if (!capL.read(frameL) || !capR.read(frameR))
            break;
    
        cv::Mat frameL_small, frameR_small;
        cv::resize(frameL, frameL_small, cv::Size(), 0.5, 0.5, cv::INTER_AREA);
        cv::resize(frameR, frameR_small, cv::Size(), 0.5, 0.5, cv::INTER_AREA);
    
        foggyStereo(frameL_small, frameR_small, disp, weights);

        cv::Mat disp8;
        disp.convertTo(disp8, CV_8U, 255.0 / MAX_DISP);
        writer.write(disp8);

        cv::Mat weights8;
        weights.convertTo(weights8, CV_8U, 255.0);
        weightWriter.write(weights8);

        if (visualize) {
            cv::Mat dispColor;
            cv::applyColorMap(disp8, dispColor, cv::COLORMAP_JET);
            cv::imshow("Foggy Stereo Disparity", dispColor);
            if (cv::waitKey(1) == 27) break;
        }
    }

    std::cout << "\rProcessed " << frameCount << " frames in "
    << std::chrono::duration_cast<std::chrono::seconds>(
           std::chrono::high_resolution_clock::now() - startTime).count()
    << " seconds\n";
    return 0;
}
