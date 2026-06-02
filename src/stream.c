/*
 * Minimal STREAM-like memory bandwidth benchmark.
 *
 * Kernels:
 *   Copy:  c[i] = a[i]
 *   Scale: b[i] = scalar * c[i]
 *   Add:   c[i] = a[i] + b[i]
 *   Triad: a[i] = b[i] + scalar * c[i]
 *
 * Bandwidth formula:
 *   Copy/Scale: 2 arrays accessed per element
 *   Add/Triad : 3 arrays accessed per element
 *
 * Build:
 *   gcc -O3 -march=native -fopenmp -DSTREAM_ARRAY_SIZE=100000000 -DNTIMES=20 src/stream.c -o build/stream
 */

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <math.h>
#include <sys/time.h>
#include <omp.h>

#ifndef STREAM_ARRAY_SIZE
#define STREAM_ARRAY_SIZE 100000000
#endif

#ifndef NTIMES
#define NTIMES 20
#endif

#ifndef OFFSET
#define OFFSET 0
#endif

static double *a;
static double *b;
static double *c;

static double mysecond(void)
{
    struct timeval tp;
    gettimeofday(&tp, NULL);
    return (double) tp.tv_sec + (double) tp.tv_usec * 1.0e-6;
}

static void checkSTREAMresults(double scalar)
{
    double aj, bj, cj;
    double asum = 0.0, bsum = 0.0, csum = 0.0;
    double epsilon = 1.e-8;
    ssize_t j;

    aj = 1.0;
    bj = 2.0;
    cj = 0.0;

    aj = 2.0 * aj;

    for (int k = 0; k < NTIMES; k++) {
        cj = aj;
        bj = scalar * cj;
        cj = aj + bj;
        aj = bj + scalar * cj;
    }

    aj = aj * (double) STREAM_ARRAY_SIZE;
    bj = bj * (double) STREAM_ARRAY_SIZE;
    cj = cj * (double) STREAM_ARRAY_SIZE;

    #pragma omp parallel for reduction(+:asum,bsum,csum)
    for (j = 0; j < STREAM_ARRAY_SIZE; j++) {
        asum += a[j];
        bsum += b[j];
        csum += c[j];
    }

    double aerr = fabs((aj - asum) / asum);
    double berr = fabs((bj - bsum) / bsum);
    double cerr = fabs((cj - csum) / csum);

    if (aerr > epsilon || berr > epsilon || cerr > epsilon) {
        printf("Validation failed: aerr=%e berr=%e cerr=%e\n", aerr, berr, cerr);
    } else {
        printf("Solution validates.\n");
    }
}

int main(void)
{
    int k;
    ssize_t j;
    double scalar = 3.0;
    double times[4][NTIMES];

    size_t bytes_per_array = STREAM_ARRAY_SIZE * sizeof(double);
    size_t total_bytes = 3 * bytes_per_array;

    printf("STREAM-like Memory Bandwidth Benchmark\n");
    printf("Array size          = %zu elements\n", (size_t)STREAM_ARRAY_SIZE);
    printf("Array element       = double, %zu bytes\n", sizeof(double));
    printf("Bytes per array     = %.2f MiB\n", bytes_per_array / 1024.0 / 1024.0);
    printf("Total memory        = %.2f MiB\n", total_bytes / 1024.0 / 1024.0);
    printf("NTIMES              = %d\n", NTIMES);
    printf("OpenMP max threads  = %d\n", omp_get_max_threads());

    if (posix_memalign((void**)&a, 64, bytes_per_array) != 0 ||
        posix_memalign((void**)&b, 64, bytes_per_array) != 0 ||
        posix_memalign((void**)&c, 64, bytes_per_array) != 0) {
        fprintf(stderr, "Allocation failed. Try smaller STREAM_ARRAY_SIZE.\n");
        return 1;
    }

    #pragma omp parallel for
    for (j = 0; j < STREAM_ARRAY_SIZE; j++) {
        a[j] = 1.0;
        b[j] = 2.0;
        c[j] = 0.0;
    }

    #pragma omp parallel for
    for (j = 0; j < STREAM_ARRAY_SIZE; j++) {
        a[j] = 2.0 * a[j];
    }

    for (k = 0; k < NTIMES; k++) {
        times[0][k] = mysecond();
        #pragma omp parallel for
        for (j = 0; j < STREAM_ARRAY_SIZE; j++)
            c[j] = a[j];
        times[0][k] = mysecond() - times[0][k];

        times[1][k] = mysecond();
        #pragma omp parallel for
        for (j = 0; j < STREAM_ARRAY_SIZE; j++)
            b[j] = scalar * c[j];
        times[1][k] = mysecond() - times[1][k];

        times[2][k] = mysecond();
        #pragma omp parallel for
        for (j = 0; j < STREAM_ARRAY_SIZE; j++)
            c[j] = a[j] + b[j];
        times[2][k] = mysecond() - times[2][k];

        times[3][k] = mysecond();
        #pragma omp parallel for
        for (j = 0; j < STREAM_ARRAY_SIZE; j++)
            a[j] = b[j] + scalar * c[j];
        times[3][k] = mysecond() - times[3][k];
    }

    const char *label[4] = {"Copy", "Scale", "Add", "Triad"};
    double bytes[4] = {
        2.0 * sizeof(double) * STREAM_ARRAY_SIZE,
        2.0 * sizeof(double) * STREAM_ARRAY_SIZE,
        3.0 * sizeof(double) * STREAM_ARRAY_SIZE,
        3.0 * sizeof(double) * STREAM_ARRAY_SIZE
    };

    printf("\nFunction    Best Rate MB/s     Avg time     Min time     Max time\n");

    for (int i = 0; i < 4; i++) {
        double avg = 0.0;
        double min = 1.0e99;
        double max = 0.0;

        for (k = 1; k < NTIMES; k++) {
            avg += times[i][k];
            if (times[i][k] < min) min = times[i][k];
            if (times[i][k] > max) max = times[i][k];
        }

        avg /= (double)(NTIMES - 1);
        printf("%-10s %15.2f %12.6f %12.6f %12.6f\n",
               label[i],
               1.0e-6 * bytes[i] / min,
               avg,
               min,
               max);
    }

    checkSTREAMresults(scalar);

    free(a);
    free(b);
    free(c);

    return 0;
}
