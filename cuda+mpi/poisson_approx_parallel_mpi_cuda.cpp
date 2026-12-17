#include <iostream>
#include <cmath>
#include <vector>
#include <algorithm>
#include <fstream>
#include <string>
#include <cstdio>
#include <mpi.h>
#include <cuda_runtime.h>

#define CUDA_CHECK(call)                                                      \
    do {                                                                      \
        cudaError_t err_ = (call);                                            \
        if (err_ != cudaSuccess) {                                            \
            std::fprintf(stderr, "CUDA error \"%s\" at %s:%d\n",              \
                         cudaGetErrorString(err_), __FILE__, __LINE__);       \
            MPI_Abort(MPI_COMM_WORLD, 1);                                     \
        }                                                                     \
    } while (0)

const int BLOCK = 256;

struct LocalGrid
{
    int M;
    int n_loc;
    int n_inner;
    int j_start;
    double A1, A2, h1, h2;
    double h1_square, h2_square;
    double diag0;

    __host__ __device__ int index(int k, int& i, int& j_loc) const
    {
        j_loc = 1 + k / (M - 1);
        i = 1 + k % (M - 1);
        return j_loc * (M + 1) + i;
    }
};

__host__ __device__ inline double mat_vec_Ap_ij(const double* p, const double* Q_arr, int abs_index,
                                               int M, double h1_square, double h2_square)
{
    double Q = Q_arr[abs_index];
    return -p[abs_index + 1] / h1_square + p[abs_index] * (2 / h1_square + 2 / h2_square + Q)
           - p[abs_index - 1] / h1_square - p[abs_index + M + 1] / h2_square - p[abs_index - M - 1] / h2_square;
}

__device__ double block_reduce_sum(double v)
{
    __shared__ double warp_sums[BLOCK / 32];
    int lane = threadIdx.x % 32;
    int warp = threadIdx.x / 32;

    for (int offset = 16; offset > 0; offset /= 2)
        v += __shfl_down_sync(0xffffffff, v, offset);
    if (lane == 0)
        warp_sums[warp] = v;
    __syncthreads();

    if (warp == 0) {
        v = (lane < BLOCK / 32) ? warp_sums[lane] : 0.0;
        for (int offset = 16; offset > 0; offset /= 2)
            v += __shfl_down_sync(0xffffffff, v, offset);
    }
    return v;
}

__device__ void store_block_sum(double v, double* partial)
{
    double block_sum = block_reduce_sum(v);
    if (threadIdx.x == 0)
        partial[blockIdx.x] = block_sum;
}

__global__ void right_part_kernel(LocalGrid g, const double* F_arr, const double* Q_arr, double* r)
{
    for (int k = blockIdx.x * blockDim.x + threadIdx.x; k < g.n_inner; k += gridDim.x * blockDim.x) {
        int i, j_loc;
        int abs_index = g.index(k, i, j_loc);
        int j = g.j_start + j_loc - 1;
        r[abs_index] = F_arr[abs_index] + Q_arr[abs_index] * sin(g.A1 + i * g.h1 + g.A2 + j * g.h2);
    }
}

__global__ void update_r_z_dot_kernel(LocalGrid g, double alpha, const double* Ap, const double* Q_arr,
                                      double* r, double* z, double* partial)
{
    double s = 0;
    for (int k = blockIdx.x * blockDim.x + threadIdx.x; k < g.n_inner; k += gridDim.x * blockDim.x) {
        int i, j_loc;
        int abs_index = g.index(k, i, j_loc);
        double r_new = r[abs_index] - alpha * Ap[abs_index];
        double z_new = r_new / (g.diag0 + Q_arr[abs_index]);
        r[abs_index] = r_new;
        z[abs_index] = z_new;
        s += z_new * r_new;
    }
    store_block_sum(s, partial);
}

__global__ void update_p_kernel(LocalGrid g, double betta, const double* z, double* p)
{
    for (int k = blockIdx.x * blockDim.x + threadIdx.x; k < g.n_inner; k += gridDim.x * blockDim.x) {
        int i, j_loc;
        int abs_index = g.index(k, i, j_loc);
        p[abs_index] = z[abs_index] + betta * p[abs_index];
    }
}

__global__ void mat_vec_Ap_dot_kernel(LocalGrid g, const double* p, const double* Q_arr,
                                      double* Ap, double* partial)
{
    double s = 0;
    for (int k = blockIdx.x * blockDim.x + threadIdx.x; k < g.n_inner; k += gridDim.x * blockDim.x) {
        int i, j_loc;
        int abs_index = g.index(k, i, j_loc);
        double ap = mat_vec_Ap_ij(p, Q_arr, abs_index, g.M, g.h1_square, g.h2_square);
        Ap[abs_index] = ap;
        s += ap * p[abs_index];
    }
    store_block_sum(s, partial);
}

__global__ void update_w_error_kernel(LocalGrid g, double alpha, const double* p, double* w, double* partial)
{
    double s = 0;
    for (int k = blockIdx.x * blockDim.x + threadIdx.x; k < g.n_inner; k += gridDim.x * blockDim.x) {
        int i, j_loc;
        int abs_index = g.index(k, i, j_loc);
        double pv = p[abs_index];
        w[abs_index] += alpha * pv;
        s += pv * pv;
    }
    store_block_sum(s, partial);
}

class PoissonSolver
{
    int M, N;
    double h1, h2, eps, delta;
    double h1_square, h2_square;
    double A1, A2, B1, B2;
    double alpha, betta;
    double zr_k, zr_k_prev, app;
    std::vector<double> w, Q_arr, F_arr;
    int j_start, j_end;
    int up_neighbour, down_neighbour;
    int rank, size;
    int n_loc;

    LocalGrid g;
    int n_blocks;
    size_t n_total;
    double *d_r, *d_z, *d_p, *d_w, *d_Ap, *d_Q, *d_F;
    double *d_partial;
    double *h_partial;
    double *h_send_up, *h_send_down;
    double *h_recv_up, *h_recv_down;

    double S_ij (int i, int j)
    {
        double x = std::abs(A1 + i * h1);
        double y = std::abs(A2 + j * h2);

        if(x >= h1 / 2 && x <= 2 - h1 / 2)
        {
            if(y - h2 / 2 >= 1 + x + h1 / 2) {
                return 0;
            } else if(y + h2 / 2 <= 1 + x - h1 / 2) {
                return h1 * h2;
            } else if(y - h2 / 2 <= 1 + x - h1 / 2) {
                double l = y + h2 / 2 - 1 - x + h1 / 2;
                return h1 * h2 - l * l / 2;
            } else if(y + h2 / 2 <= 1 + x + h1 / 2) {
                return (x - y + 1 + h1 / 2) * h2;
            } else {
                double l = x + h1 / 2 - y + h2 / 2 + 1;
                return l * l / 2;
            }
        }
        else if(x >= 2 + h1 / 2 && x <= 5 - h1 / 2)
        {
            if(y - h2 / 2 >= 5 - x + h1 / 2) {
                return 0;
            } else if(y + h2 / 2 <= 5 - x - h1 / 2) {
                return h1 * h2;
            } else if(y - h2 / 2 <= 5 - x - h1 / 2) {
                double l = y + h2 / 2 - 5 + x + h1 / 2;
                return h1 * h2 - l * l / 2;
            } else if(y + h2 / 2 <= 5 - x + h1 / 2) {
                return (5 - x - y + h1 / 2) * h2;
            } else {
                double l = 5 - x + h1 / 2 - y + h2 / 2;
                return l * l / 2;
            }
        }
        else if(x < h1 / 2)
        {
            if(y + h2 / 2 <= 1) {
                return h1 * h2;
            } else if (y >= 1 + h1 / 2 + h2 / 2) {
                return 0;
            } else if (y + h2 / 2 >= 1 && y + h2 / 2 <= 1 + h1 / 2) {
                double l = y + h2 / 2 - 1;
                return h1 * h2 - l * l;
            } else if (y - h2 / 2 <= 1) {
                double l1 = 1 - y + h2 / 2;
                double l2 = 1 + h1 / 2 + h2 / 2 - y;
                return (l1 + l2) * h1 / 2;
            } else {
                double l = 1 + h1 / 2 + h2 / 2 - y;
                return l * l;
            }
        }
        else if(x < 2 + h1 / 2)
        {
            if(y + h2 / 2 <= 3 - h1 / 2) {
                return h1 * h2;
            } else if (y - h2 / 2 >= 3) {
                return 0;
            } else if (y + h2 / 2 >= 3 - h1 / 2 && y + h2 / 2 <= 3) {
                double l = y + h2 / 2 - 3 + h1 / 2;
                return h1 * h2 - l * l;
            } else if (y - h2 / 2 <= 3 - h1 / 2) {
                double l1 = 3 - y + h2 / 2;
                double l2 = 3 - h1 / 2 - y + h2 / 2;
                return (l1 + l2) * h1 / 2;
            } else {
                double l = 3 - y + h2 / 2;
                return l * l;
            }
        }
        return 0;
    }

    void values_Q_F() {
        int j = j_start - 1;
        for(int j_loc = 1; j_loc <= n_loc; j_loc++) {
            ++j;
            for(int i = 1; i < M; i++) {
                int abs_index = j_loc * (M + 1) + i;
                double S = S_ij(i, j);
                Q_arr[abs_index] = (h1 * h2 - S) / (h1 * h2 * eps * eps);
                F_arr[abs_index] = S / (h1 * h2);
            }
        }
    }

    double right_part_ij(int i, int j_loc, int j)
    {
        int abs_index = j_loc * (M + 1) + i;
        return F_arr[abs_index] + Q_arr[abs_index] * std::sin(A1 + i * h1 + A2 + j * h2);
    }

    double finish_dot()
    {
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaMemcpy(h_partial, d_partial, n_blocks * sizeof(double), cudaMemcpyDeviceToHost));
        double s = 0;
        for (int b = 0; b < n_blocks; b++)
            s += h_partial[b];
        return s;
    }

    void right_part()
    {
        right_part_kernel<<<n_blocks, BLOCK>>>(g, d_F, d_Q, d_r);
        CUDA_CHECK(cudaGetLastError());
    }

    double update_r_z_dot_zr()
    {
        update_r_z_dot_kernel<<<n_blocks, BLOCK>>>(g, alpha, d_Ap, d_Q, d_r, d_z, d_partial);
        return finish_dot();
    }

    void update_p()
    {
        update_p_kernel<<<n_blocks, BLOCK>>>(g, betta, d_z, d_p);
        CUDA_CHECK(cudaGetLastError());
    }

    double mat_vec_Ap_dot(const double* d_v)
    {
        mat_vec_Ap_dot_kernel<<<n_blocks, BLOCK>>>(g, d_v, d_Q, d_Ap, d_partial);
        return finish_dot();
    }

    double update_w_error_w()
    {
        update_w_error_kernel<<<n_blocks, BLOCK>>>(g, alpha, d_p, d_w, d_partial);
        return alpha * alpha * finish_dot() * h1 * h2;
    }

    void exchange(double* d_v)
    {
        const int row = M + 1;
#ifdef CUDA_AWARE_MPI
        CUDA_CHECK(cudaDeviceSynchronize());
        MPI_Sendrecv(d_v + n_loc * row, row, MPI_DOUBLE, up_neighbour, 0, d_v, row, MPI_DOUBLE, down_neighbour, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        MPI_Sendrecv(d_v + row, row, MPI_DOUBLE, down_neighbour, 1, d_v + (n_loc + 1) * row, row, MPI_DOUBLE, up_neighbour, 1, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
#else
        if (up_neighbour != MPI_PROC_NULL)
            CUDA_CHECK(cudaMemcpy(h_send_up, d_v + n_loc * row, row * sizeof(double), cudaMemcpyDeviceToHost));
        if (down_neighbour != MPI_PROC_NULL)
            CUDA_CHECK(cudaMemcpy(h_send_down, d_v + row, row * sizeof(double), cudaMemcpyDeviceToHost));

        MPI_Sendrecv(h_send_up, row, MPI_DOUBLE, up_neighbour, 0, h_recv_down, row, MPI_DOUBLE, down_neighbour, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        MPI_Sendrecv(h_send_down, row, MPI_DOUBLE, down_neighbour, 1, h_recv_up, row, MPI_DOUBLE, up_neighbour, 1, MPI_COMM_WORLD, MPI_STATUS_IGNORE);

        if (down_neighbour != MPI_PROC_NULL)
            CUDA_CHECK(cudaMemcpy(d_v, h_recv_down, row * sizeof(double), cudaMemcpyHostToDevice));
        if (up_neighbour != MPI_PROC_NULL)
            CUDA_CHECK(cudaMemcpy(d_v + (n_loc + 1) * row, h_recv_up, row * sizeof(double), cudaMemcpyHostToDevice));
#endif
    }

    void copy_w_to_host()
    {
        CUDA_CHECK(cudaMemcpy(w.data(), d_w, n_total * sizeof(double), cudaMemcpyDeviceToHost));
    }

    double* device_alloc_zero()
    {
        double* ptr;
        CUDA_CHECK(cudaMalloc(&ptr, n_total * sizeof(double)));
        CUDA_CHECK(cudaMemset(ptr, 0, n_total * sizeof(double)));
        return ptr;
    }

public:
    PoissonSolver(int M_, int N_, double A1_, double B1_, double A2_, double B2_, double delta_, int rank_, int size_)
    {
        M = M_;
        N = N_;
        A1 = A1_;
        B1 = B1_;
        A2 = A2_;
        B2 = B2_;
        delta = delta_;
        h1 = (B1 - A1) / M;
        h2 = (B2 - A2) / N;
        h1_square = h1 * h1;
        h2_square = h2 * h2;
        eps = std::max(h1_square, h2_square);

        rank = rank_;
        size = size_;

        int step = (N - 1) / size_;
        int rem = (N - 1) % size_;
        j_start = 1 + rank_ * step + std::min(rank_, rem);
        j_end = j_start + step + (rank_ < rem ? 1 : 0);
        n_loc = j_end - j_start;

        n_total = (size_t)(M + 1) * (n_loc + 2);
        w.resize(n_total, 0);
        Q_arr.resize(n_total, 0);
        F_arr.resize(n_total, 0);

        if(rank_ == 0){
            down_neighbour = MPI_PROC_NULL;
        } else {
            down_neighbour = rank_ - 1;
        }

        if(rank_ == size_ - 1){
            up_neighbour = MPI_PROC_NULL;
        } else {
            up_neighbour = rank_ + 1;
        }

        values_Q_F();

        g.M = M;
        g.n_loc = n_loc;
        g.n_inner = (M - 1) * n_loc;
        g.j_start = j_start;
        g.A1 = A1;
        g.A2 = A2;
        g.h1 = h1;
        g.h2 = h2;
        g.h1_square = h1_square;
        g.h2_square = h2_square;
        g.diag0 = 2 / h1_square + 2 / h2_square;

        int device, n_sm;
        CUDA_CHECK(cudaGetDevice(&device));
        CUDA_CHECK(cudaDeviceGetAttribute(&n_sm, cudaDevAttrMultiProcessorCount, device));
        n_blocks = std::min((g.n_inner + BLOCK - 1) / BLOCK, 8 * n_sm);
        n_blocks = std::max(n_blocks, 1);

        d_r = device_alloc_zero();
        d_z = device_alloc_zero();
        d_p = device_alloc_zero();
        d_w = device_alloc_zero();
        d_Ap = device_alloc_zero();
        d_Q = device_alloc_zero();
        d_F = device_alloc_zero();
        CUDA_CHECK(cudaMemcpy(d_Q, Q_arr.data(), n_total * sizeof(double), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_F, F_arr.data(), n_total * sizeof(double), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMalloc(&d_partial, n_blocks * sizeof(double)));

        CUDA_CHECK(cudaMallocHost(&h_partial, n_blocks * sizeof(double)));
        CUDA_CHECK(cudaMallocHost(&h_send_up, (M + 1) * sizeof(double)));
        CUDA_CHECK(cudaMallocHost(&h_send_down, (M + 1) * sizeof(double)));
        CUDA_CHECK(cudaMallocHost(&h_recv_up, (M + 1) * sizeof(double)));
        CUDA_CHECK(cudaMallocHost(&h_recv_down, (M + 1) * sizeof(double)));
    }

    ~PoissonSolver()
    {
        cudaFree(d_r);
        cudaFree(d_z);
        cudaFree(d_p);
        cudaFree(d_w);
        cudaFree(d_Ap);
        cudaFree(d_Q);
        cudaFree(d_F);
        cudaFree(d_partial);
        cudaFreeHost(h_partial);
        cudaFreeHost(h_send_up);
        cudaFreeHost(h_send_down);
        cudaFreeHost(h_recv_up);
        cudaFreeHost(h_recv_down);
    }

    PoissonSolver(const PoissonSolver&) = delete;
    PoissonSolver& operator=(const PoissonSolver&) = delete;

    int CG()
    {
        right_part();

        if(rank == 0) {
            for(int i = 0; i <= M; i++) {
                w[i] = std::sin(A1 + i * h1 + A2);
            }
        }

        if(rank == size - 1) {
            for(int i = 0; i <= M; i++) {
                w[(n_loc + 1) * (M + 1) + i] = std::sin(A1 + i * h1 + B2);
            }
        }
        for(int j_loc = 0; j_loc <= n_loc + 1; j_loc++) {
            w[j_loc * (M + 1)] = std::sin(A1 + A2 + (j_start + j_loc - 1) * h2);
            w[j_loc * (M + 1) + M] = std::sin(B1 + A2 + (j_start + j_loc - 1) * h2);
        }
        CUDA_CHECK(cudaMemcpy(d_w, w.data(), n_total * sizeof(double), cudaMemcpyHostToDevice));

        exchange(d_w);
        mat_vec_Ap_dot(d_w);

        alpha = 1;
        zr_k = update_r_z_dot_zr();
        MPI_Allreduce(MPI_IN_PLACE, &zr_k, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);

        betta = 0;
        update_p();

        exchange(d_p);
        app = mat_vec_Ap_dot(d_p);
        MPI_Allreduce(MPI_IN_PLACE, &app, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);

        alpha = zr_k / app;

        zr_k_prev = zr_k;

        int iter = 1;
        double glob_err, loc_err = update_w_error_w();
        MPI_Allreduce(&loc_err, &glob_err, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
        glob_err = std::sqrt(glob_err);

        while (glob_err >= delta && iter < (N - 1) * (M - 1))
        {
            zr_k = update_r_z_dot_zr();
            MPI_Allreduce(MPI_IN_PLACE, &zr_k, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);

            betta = zr_k / zr_k_prev;
            update_p();

            exchange(d_p);
            app = mat_vec_Ap_dot(d_p);
            MPI_Allreduce(MPI_IN_PLACE, &app, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);

            alpha = zr_k / app;
            zr_k_prev = zr_k;
            ++iter;

            loc_err = update_w_error_w();
            MPI_Allreduce(&loc_err, &glob_err, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
            glob_err = std::sqrt(glob_err);
        }
        return iter;
    }

    double relative_error()
    {
        exchange(d_w);
        copy_w_to_host();
        double res = 0;
        double norm_B = 0;
        int j = j_start - 1;
        for(int j_loc = 1; j_loc <= n_loc; j_loc++) {
            ++j;
            for(int i = 1; i < M; i++) {
                double B = right_part_ij(i, j_loc, j);
                double diff = B - mat_vec_Ap_ij(w.data(), Q_arr.data(), j_loc * (M + 1) + i, M, h1_square, h2_square);
                res += diff * diff;
                norm_B += B * B;
            }
        }
        MPI_Allreduce(MPI_IN_PLACE, &res, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
        MPI_Allreduce(MPI_IN_PLACE, &norm_B, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
        return std::sqrt(res / norm_B);
    }

    void save_w(const std::string& filename)
    {
        copy_w_to_host();

        int first, last;
        if(rank == 0) {
            first = 0;
        } else {
            first = 1;
        }

        if (rank == size - 1) {
            last = n_loc + 1;
        } else {
            last =  n_loc;
        }

        std::vector<int> counts, displs;
        std::vector<double> w_glob;
        if (rank == 0) {
            counts.resize(size);
            displs.resize(size);
            int step = (N - 1) / size;
            int rem = (N - 1) % size;
            for (int r = 0; r < size; r++) {
                int js = 1 + r * step + std::min(r, rem);
                int nl = step + (r < rem ? 1 : 0);
                int f = (r == 0) ? 0 : 1;
                int l = (r == size - 1) ? nl + 1 : nl;
                counts[r] = (l - f + 1) * (M + 1);
                displs[r] = (js + f - 1) * (M + 1);
            }
            w_glob.resize((size_t)(M + 1) * (N + 1));
        }

        MPI_Gatherv(&w[first * (M + 1)], (last - first + 1) * (M + 1), MPI_DOUBLE, w_glob.data(), counts.data(), displs.data(), MPI_DOUBLE, 0, MPI_COMM_WORLD);

        if (rank != 0) {
            return;
        }

        std::ofstream out(filename);
        for (int j = 0; j <= N; j++) {
            for (int i = 0; i <= M; i++) {
                out << A1 + i * h1 << " " << A2 + j * h2 << " " << w_glob[(size_t)j * (M + 1) + i] << "\n";
            }
            out << "\n";
        }
    }
};

static void select_gpu(int rank)
{
    MPI_Comm node_comm;
    MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, rank, MPI_INFO_NULL, &node_comm);
    int local_rank;
    MPI_Comm_rank(node_comm, &local_rank);
    MPI_Comm_free(&node_comm);

    int n_devices = 0;
    CUDA_CHECK(cudaGetDeviceCount(&n_devices));
    if (n_devices == 0) {
        std::fprintf(stderr, "No CUDA devices found\n");
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    CUDA_CHECK(cudaSetDevice(local_rank % n_devices));
    CUDA_CHECK(cudaFree(0));
}

int main(int argc, char **argv)
{
    MPI_Init(&argc, &argv);
    int rank;
    int size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    select_gpu(rank);

    int M, N;
    if(rank == 0){
        std::cin >> M >> N;
        if(size > N - 1){
            std::cout << "MPI pocesses is bigger than the size of the grid!" << std::endl;
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
    }

    MPI_Bcast(&M, 1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Bcast(&N, 1, MPI_INT, 0, MPI_COMM_WORLD);

    {
        PoissonSolver Ps(M, N, -5, 5, -3, 3, 1e-6, rank, size);

        MPI_Barrier(MPI_COMM_WORLD);
        auto start = MPI_Wtime();
        int iter = Ps.CG();
        MPI_Barrier(MPI_COMM_WORLD);
        auto end = MPI_Wtime();

        auto elapsed = end - start;
        MPI_Allreduce(MPI_IN_PLACE, &elapsed, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);

        auto error = Ps.relative_error();

        if(rank == 0){
            std::cout << "N_iter = " << iter << std::endl;
            std::cout << "Time elapsed: " << elapsed << " s\n";
            std::cout << "Error = " << error << std::endl;
        }

        Ps.save_w("solution_" + std::to_string(M) + "x" + std::to_string(N) + ".txt");
    }

    MPI_Finalize();
    return 0;
}
