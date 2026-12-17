#include <iostream>
#include <cmath>
#include <vector>
#include <chrono>
#include <algorithm>
#include <fstream>
#include <string>
#include <mpi.h>
#include <omp.h>


class PoissonSolver
{
    int M, N;
    double h1, h2, eps, delta;
    double h1_square, h2_square;
    double A1, A2, B1, B2;
    double alpha, betta;
    double zr_k, zr_k_prev, app;
    std::vector<double> r, z, p, w, Ap, Q_arr, F_arr;
    int j_start, j_end;
    int up_neighbour, down_neighbour;
    int rank, size;
    int n_loc;
    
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
        #pragma omp parallel for
        for(int j_loc = 1; j_loc <= n_loc; j_loc++) {
            int j = j_start + j_loc - 1;
            for(int i = 1; i < M; i++) {
                int abs_index = j_loc * (M + 1) + i;
                double S = S_ij(i, j);
                Q_arr[abs_index] = (h1 * h2 - S) / (h1 * h2 * eps * eps);
                F_arr[abs_index] = S / (h1 * h2);
            }
        }
    }

    double mat_vec_Ap_ij(const std::vector<double>& p, int i, int j)
    {
        int abs_index = j * (M + 1) + i;
        double Q = Q_arr[abs_index];
        return -p[abs_index + 1] / h1_square + p[abs_index] * (2 / h1_square + 2 / h2_square + Q) - p[abs_index - 1] / h1_square - p[abs_index + M + 1] / h2_square - p[abs_index - M - 1] / h2_square;
    }

    void mat_vec_Ap(const std::vector<double>& p)
    {
        #pragma omp parallel for
        for(int j_loc = 1; j_loc <= n_loc; j_loc++) {
            for(int i = 1; i < M; i++) {
                int abs_index = j_loc * (M + 1) + i;
                Ap[abs_index] = mat_vec_Ap_ij(p, i, j_loc);
            }
        }
    }

    double right_part_ij(int i, int j_loc, int j)
    {
        int abs_index = j_loc * (M + 1) + i;
        return F_arr[abs_index] + Q_arr[abs_index] * std::sin(A1 + i * h1 + A2 + j * h2);
    }

    void right_part()
    {
        #pragma omp parallel for
        for(int j_loc = 1; j_loc <= n_loc; j_loc++) {
            int j = j_start + j_loc - 1;
            for(int i = 1; i < M; i++) {
                int abs_index = j_loc * (M + 1) + i;
                r[abs_index] = right_part_ij(i, j_loc, j);
            }
        }
    }

    void z_from_r()
    {
        #pragma omp parallel for
        for(int j_loc = 1; j_loc <= n_loc; j_loc++) {
            for(int i = 1; i < M; i++) {
                int abs_index = j_loc * (M + 1) + i;
                z[abs_index] = r[abs_index] / (2 / h1_square + 2 / h2_square + Q_arr[abs_index]);
            }
        }
    }

    void update_r() 
    {
        #pragma omp parallel for
        for(int j_loc = 1; j_loc <= n_loc; j_loc++) {
            for(int i = 1; i < M; i++) {
                int abs_index = j_loc * (M + 1) + i;
                r[abs_index] -= alpha * Ap[abs_index];
            }
        }
    }

    void dot_prod_Ap_p()
    {
        double s = 0;
        #pragma omp parallel for reduction(+:s)
        for(int j_loc = 1; j_loc <= n_loc; j_loc++) {
            for(int i = 1; i < M; i++) {
                int abs_index = j_loc * (M + 1) + i;
                s += Ap[abs_index] * p[abs_index];
            }
        }
        app = s;
    }

    void dot_prod_z_r()
    {
        double s = 0;
        #pragma omp parallel for reduction(+:s)
        for(int j_loc = 1; j_loc <= n_loc; j_loc++) {
            for(int i = 1; i < M; i++) {
                int abs_index = j_loc * (M + 1) + i;
                s += z[abs_index] * r[abs_index];
            }
        }
        zr_k = s;
    }

    void update_p()
    {
        #pragma omp parallel for
        for(int j_loc = 1; j_loc <= n_loc; j_loc++) {
            for(int i = 1; i < M; i++) {
                int abs_index = j_loc * (M + 1) + i;
                p[abs_index] = z[abs_index] + betta * p[abs_index];
            }
        }
    }

    void update_w()
    {
        #pragma omp parallel for
        for(int j_loc = 1; j_loc <= n_loc; j_loc++) {
            for(int i = 1; i < M; i++) {
                int abs_index = j_loc * (M + 1) + i;
                w[abs_index] += alpha * p[abs_index];
            }
        }
    }

    double error_w()
    {
        double error = 0;
        #pragma omp parallel for reduction(+:error)
        for(int j_loc = 1; j_loc <= n_loc; j_loc++) {
            for(int i = 1; i < M; i++) {
                int abs_index = j_loc * (M + 1) + i;
                error += p[abs_index] * p[abs_index];
            }
        }
        return alpha * alpha * error * h1 * h2;
    }

    void exchange(std::vector<double>& v)
    {
        MPI_Sendrecv(&v[n_loc * (M + 1)], M + 1, MPI_DOUBLE, up_neighbour, 0, &v[0], M + 1, MPI_DOUBLE, down_neighbour, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        MPI_Sendrecv(&v[M + 1], M + 1, MPI_DOUBLE, down_neighbour, 1, &v[(n_loc + 1) * (M + 1)], M + 1, MPI_DOUBLE, up_neighbour, 1, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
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

        r.resize((M + 1) * (n_loc + 2), 0);
        z.resize((M + 1) * (n_loc + 2), 0);
        p.resize((M + 1) * (n_loc + 2), 0);
        Ap.resize((M + 1) * (n_loc + 2), 0);
        w.resize((M + 1) * (n_loc + 2), 0);
        Q_arr.resize((M + 1) * (n_loc + 2), 0);
        F_arr.resize((M + 1) * (n_loc + 2), 0);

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
    }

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

        exchange(w);
        mat_vec_Ap(w);

        for(int j = 1; j <= n_loc; j++) {
            for(int i = 1; i < M; i++) {
                int abs_index = j * (M + 1) + i;
                r[abs_index] -= Ap[abs_index];
            }
        }

        z_from_r();

        for(int j = 1; j <= n_loc; j++) {
            for(int i = 1; i < M; i++) {
                int abs_index = j * (M + 1) + i;
                p[abs_index] = z[abs_index];
            }
        }

        dot_prod_z_r();
        MPI_Allreduce(MPI_IN_PLACE, &zr_k, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);

        exchange(p);
        mat_vec_Ap(p);

        dot_prod_Ap_p();
        MPI_Allreduce(MPI_IN_PLACE, &app, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);

        alpha = zr_k / app;

        for(int j = 1; j <= n_loc; j++) {
            for(int i = 1; i < M; i++) {
                int abs_index = j * (M + 1) + i;
                w[abs_index] = alpha * p[abs_index];
            }
        }

        zr_k_prev = zr_k;

        int iter = 1;
        double glob_err, loc_err = error_w();
        MPI_Allreduce(&loc_err, &glob_err, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
        glob_err = std::sqrt(glob_err);

        while (glob_err >= delta && iter < (N - 1) * (M - 1))
        {
            update_r();
            z_from_r();

            dot_prod_z_r();
            MPI_Allreduce(MPI_IN_PLACE, &zr_k, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);

            betta = zr_k / zr_k_prev;
            update_p();

            exchange(p);
            mat_vec_Ap(p);

            dot_prod_Ap_p();
            MPI_Allreduce(MPI_IN_PLACE, &app, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);

            alpha = zr_k / app;
            update_w();
            zr_k_prev = zr_k;
            ++iter;

            loc_err = error_w();
            MPI_Allreduce(&loc_err, &glob_err, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
            glob_err = std::sqrt(glob_err);
        }
        return iter;
    }

    double relative_error()
    {
        exchange(w);
        double res = 0;
        double norm_B = 0;
        int j = j_start - 1;;
        for(int j_loc = 1; j_loc <= n_loc; j_loc++) {
            ++j;
            for(int i = 1; i < M; i++) {
                double B = right_part_ij(i, j_loc, j);
                double diff = B - mat_vec_Ap_ij(w, i, j_loc);
                res += diff * diff;
                norm_B += B * B;
            }
        }
        MPI_Allreduce(MPI_IN_PLACE, &res, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
        MPI_Allreduce(MPI_IN_PLACE, &norm_B, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
        return std::sqrt(res / norm_B);
    }

    void save_w(const std::string& filename) const
    {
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
            w_glob.resize((M + 1) * (N + 1));
        }

        MPI_Gatherv(&w[first * (M + 1)], (last - first + 1) * (M + 1), MPI_DOUBLE, w_glob.data(), counts.data(), displs.data(), MPI_DOUBLE, 0, MPI_COMM_WORLD);

        if (rank != 0) {
            return;
        }

        std::ofstream out(filename);
        for (int j = 0; j <= N; j++) {
            for (int i = 0; i <= M; i++) {
                out << A1 + i * h1 << " " << A2 + j * h2 << " " << w_glob[j * (M + 1) + i] << "\n";
            }
            out << "\n";
        }
    }
};

int main(int argc, char **argv)
{
    MPI_Init(&argc, &argv);
    int rank; 
    int size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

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

    PoissonSolver Ps(M, N, -5, 5, -3, 3, 1e-6, rank, size);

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
    MPI_Finalize();
    return 0;
}