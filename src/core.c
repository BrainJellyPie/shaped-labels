/* Core loops for shaped labels.
   Build: gcc -O3 -march=native -ffast-math -shared -fPIC core.c -o libcore.so -lm */
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    uint64_t s;
} rng_t;
static inline uint64_t next64(rng_t *r) {
    uint64_t z = (r->s += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}
static inline double unif(rng_t *r) { return (next64(r) >> 11) * (1.0 / 9007199254740992.0); }
static void shuffle(int *p, int n, rng_t *r) {
    for (int i = n - 1; i > 0; i--) {
        int j = (int)(unif(r) * (i + 1));
        int t = p[i];
        p[i] = p[j];
        p[j] = t;
    }
}

/* Nearest-neighbor path over standardized inputs. The array order receives the sequence of visited examples. */
void nn_path(int n, int p, const float *Z, int start, int *order) {
    int *rest = malloc(n * sizeof(int));
    int m = 0;
    for (int i = 0; i < n; i++)
        if (i != start)
            rest[m++] = i;
    order[0] = start;
    int cur = start;
    for (int t = 1; t < n; t++) {
        float best = 1e30f;
        int bj = 0;
        const float *a = Z + (size_t)cur * p;
        for (int j = 0; j < m; j++) {
            const float *b = Z + (size_t)rest[j] * p;
            float d = 0;
            for (int k = 0; k < p; k++) {
                float u = a[k] - b[k];
                d += u * u;
            }
            if (d < best) {
                best = d;
                bj = j;
            }
        }
        cur = rest[bj];
        order[t] = cur;
        rest[bj] = rest[--m];
    }
    free(rest);
}

/* Construction in the proof of Theorem 1: move z inside [-1,1]^n along the null space of A (r x n, stored per example
   as A[i*r+k]) until at most r entries lie strictly between -1 and 1. Columns are processed in groups of r+1. */
void null_space_rounding(int n, int r, const double *A, double *z, const int *order) {
    int m = r + 1;
    int *act = malloc(m * sizeof(int));
    int na = 0, pos = 0;
    double *M = malloc((size_t)r * m * sizeof(double));
    int *piv = malloc(r * sizeof(int));
    double *u = malloc(m * sizeof(double));
    while (1) {
        while (na < m && pos < n) {
            int i = order[pos++];
            if (fabs(z[i]) < 1 - 1e-9)
                act[na++] = i;
        }
        if (na < m)
            break;
        for (int j = 0; j < m; j++)
            for (int k = 0; k < r; k++)
                M[k * m + j] = A[(size_t)act[j] * r + k];
        int row = 0;
        int isp[4096];
        for (int j = 0; j < m; j++)
            isp[j] = -1;
        for (int col = 0; col < m && row < r; col++) {
            int b = row;
            double bv = fabs(M[row * m + col]);
            for (int k = row + 1; k < r; k++) {
                double v = fabs(M[k * m + col]);
                if (v > bv) {
                    bv = v;
                    b = k;
                }
            }
            if (bv < 1e-10)
                continue;
            if (b != row)
                for (int j = col; j < m; j++) {
                    double t = M[row * m + j];
                    M[row * m + j] = M[b * m + j];
                    M[b * m + j] = t;
                }
            double iv = 1.0 / M[row * m + col];
            for (int j = col; j < m; j++)
                M[row * m + j] *= iv;
            for (int k = 0; k < r; k++)
                if (k != row) {
                    double fct = M[k * m + col];
                    if (fct != 0)
                        for (int j = col; j < m; j++)
                            M[k * m + j] -= fct * M[row * m + j];
                }
            piv[row] = col;
            isp[col] = row;
            row++;
        }
        int fr = -1;
        for (int j = m - 1; j >= 0; j--)
            if (isp[j] < 0) {
                fr = j;
                break;
            }
        for (int j = 0; j < m; j++)
            u[j] = 0;
        u[fr] = 1;
        for (int k = 0; k < row; k++)
            u[piv[k]] = -M[k * m + fr];
        double a = 1e300, b = 1e300;
        for (int j = 0; j < m; j++) {
            double x = z[act[j]];
            if (u[j] > 1e-14) {
                a = fmin(a, (1 - x) / u[j]);
                b = fmin(b, (1 + x) / u[j]);
            } else if (u[j] < -1e-14) {
                a = fmin(a, (-1 - x) / u[j]);
                b = fmin(b, (x - 1) / u[j]);
            }
        }
        double s = a <= b ? a : -b;
        int w = 0;
        for (int j = 0; j < m; j++) {
            int i = act[j];
            z[i] += s * u[j];
            if (fabs(z[i]) >= 1 - 1e-9)
                z[i] = z[i] > 0 ? 1 : -1;
            else
                act[w++] = i;
        }
        if (w == m) { /* numerical tie: round the entry nearest to -1 or 1 */
            int bj = 0;
            double bv = -1;
            for (int j = 0; j < m; j++)
                if (fabs(z[act[j]]) > bv) {
                    bv = fabs(z[act[j]]);
                    bj = j;
                }
            z[act[bj]] = z[act[bj]] > 0 ? 1 : -1;
            act[bj] = act[m - 1];
            w = m - 1;
        }
        na = w;
    }
    free(act);
    free(M);
    free(piv);
    free(u);
}

/* Search for shaped labels. Example i may take any of L candidates cand[i*L+j] from a list of values C (M x K). The
   target Y is n x K. Minimizes  sum_g |sum_i v_gi e_i|^2 + |F'e|_F^2 + mu*|e|_F^2  with e_i = Y_i - C[cand[i,code_i]].
   mu is the weight of the penalty on the size of the errors. The return value is the number of passes. */
int search_labels(int n, int K, const float *Y, int M, const float *C, int L, const int *cand, int *code,
                  const int *ptr, const int *grp, const float *val, int ng, int D, const float *F, double mu,
                  int passes, double hot, uint64_t seed, double *trace) {
    rng_t r = {seed * 611953u + 91u};
    float *S = calloc((size_t)(ng > 0 ? ng : 1) * K, sizeof(float)),
          *R = calloc((size_t)(D > 0 ? D : 1) * K, sizeof(float));
    int *perm = malloc(n * sizeof(int));
    float *w = malloc(n * sizeof(float)), *d = malloc(K * sizeof(float)), *e = malloc(K * sizeof(float)),
          *z = malloc(K * sizeof(float));
    double cc = 0;
    for (int i = 0; i < n; i++) {
        perm[i] = i;
        const float *f = F + (size_t)i * D, *c = C + (size_t)cand[(size_t)i * L + code[i]] * K, *y = Y + (size_t)i * K;
        float q = 0;
        for (int k = 0; k < K; k++)
            e[k] = y[k] - c[k];
        for (int t = ptr[i]; t < ptr[i + 1]; t++) {
            float v = val[t], *s = S + (size_t)grp[t] * K;
            q += v * v;
            for (int k = 0; k < K; k++)
                s[k] += v * e[k];
        }
        for (int m = 0; m < D; m++) {
            float v = f[m], *s = R + (size_t)m * K;
            q += v * v;
            for (int k = 0; k < K; k++)
                s[k] += v * e[k];
        }
        w[i] = q + mu;
        float s2 = 0;
        for (int j = 0; j < L; j++) {
            const float *a = C + (size_t)cand[(size_t)i * L + j] * K;
            for (int k = 0; k < K; k++)
                s2 += (a[k] - c[k]) * (a[k] - c[k]);
        }
        cc += w[i] * s2 / (L > 1 ? L - 1 : 1);
    }
    cc /= n;
    int s;
    for (s = 0; s < passes; s++) {
        double u = 1.0 - 1.25 * s / passes, T = u > 0 ? hot * cc * u * u : 0;
        int changed = 0;
        shuffle(perm, n, &r);
        for (int m = 0; m < n; m++) {
            int i = perm[m];
            const float *f = F + (size_t)i * D, *c = C + (size_t)cand[(size_t)i * L + code[i]] * K,
                        *y = Y + (size_t)i * K;
            int p0 = ptr[i], p1 = ptr[i + 1];
            /* gradient with respect to e_i, computed once per example */
            for (int k = 0; k < K; k++)
                z[k] = mu * (y[k] - c[k]);
            for (int t = p0; t < p1; t++) {
                const float v = val[t], *q = S + (size_t)grp[t] * K;
                for (int k = 0; k < K; k++)
                    z[k] += v * q[k];
            }
            for (int h = 0; h < D; h++) {
                const float v = f[h], *q = R + (size_t)h * K;
                for (int k = 0; k < K; k++)
                    z[k] += v * q[k];
            }
            int bj = -1;
            double bg = 1e300;
            for (int j = 0; j < L; j++) {
                if (j == code[i])
                    continue;
                const float *a = C + (size_t)cand[(size_t)i * L + j] * K;
                float n2 = 0, l = 0;
                for (int k = 0; k < K; k++) {
                    float x = a[k] - c[k];
                    n2 += x * x;
                    l += x * z[k];
                }
                double g = (double)w[i] * n2 - 2.0 * l;
                if (T > 0)
                    g += T * log(-log(unif(&r) * 0.999999 +
                                      5e-7)); /* random choice with probability proportional to exp(-J/T) */
                if (g < bg) {
                    bg = g;
                    bj = j;
                }
            }
            double stay = T > 0 ? T * log(-log(unif(&r) * 0.999999 + 5e-7)) : 0;
            if (bj >= 0 && bg < stay - 1e-12) {
                const float *a = C + (size_t)cand[(size_t)i * L + bj] * K;
                for (int k = 0; k < K; k++)
                    d[k] = a[k] - c[k];
                code[i] = bj;
                changed++;
                for (int t = p0; t < p1; t++) {
                    const float v = val[t];
                    float *q = S + (size_t)grp[t] * K;
                    for (int k = 0; k < K; k++)
                        q[k] -= v * d[k];
                }
                for (int h = 0; h < D; h++) {
                    const float v = f[h];
                    float *q = R + (size_t)h * K;
                    for (int k = 0; k < K; k++)
                        q[k] -= v * d[k];
                }
            }
        }
        if (trace) {
            double o = 0;
            for (size_t g = 0; g < (size_t)ng * K; g++)
                o += (double)S[g] * S[g];
            for (size_t g = 0; g < (size_t)D * K; g++)
                o += (double)R[g] * R[g];
            trace[s] = o;
        }
        if (!changed && T == 0) {
            s++;
            break;
        }
    }
    free(S);
    free(R);
    free(perm);
    free(w);
    free(d);
    free(e);
    free(z);
    return s;
}
