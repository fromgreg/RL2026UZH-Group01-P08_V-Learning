/*
 * Training core of decentralized V-learning (Jin et al., 2021, Algorithm 1) with the FTRL bandit
 * (Algorithm 5). Called from Python through ctypes; see vlearning/train.py.
 *
 * Every player j runs its own copy of Algorithm 1 and sees only its own reward. Per (h, s) it keeps
 *   N[j,h,s]        visit count,
 *   Vt[j,h,s]       untruncated optimistic estimate (line 7),  V[j,h,s] = min(H+1-h, Vt)  (line 8),
 *   L[j,h,s,a]      FTRL state: the alpha-weighted average of the loss estimates. Algorithm 5's exponent
 *                   (eta_t / w_t) * sum_i w_i lhat_i equals (eta_t / alpha_t) * L_t with
 *                   L_t = (1 - alpha_t) L_{t-1} + alpha_t lhat_t, because w_i / w_t = alpha_t^i / alpha_t.
 *   theta[j,h,s,a]  current bandit strategy = pi_{j,h}(. | s).
 * For the analysis only, it also runs the pessimistic update of eqs. (10)-(11): Vlt, Vl = max(0, Vlt).
 *
 * Indices: steps h = 0..H-1 (paper's h = 1..H), V at h = H is 0. Joint action index = sum_j a_j A^j.
 * Learning rate alpha_t = (lam + 1) / (lam + t); lam = H is the paper's choice, lam = 0 is 1/t.
 */
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static uint64_t rng_state;
static inline uint64_t next_u64(void) { /* splitmix64 */
    uint64_t z = (rng_state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}
static inline double unif(void) { return (next_u64() >> 11) * (1.0 / 9007199254740992.0); }

static int sample(const double *p, int n) {
    double u = unif(), c = 0.0;
    for (int i = 0; i < n - 1; i++) { c += p[i]; if (u < c) return i; }
    return n - 1;
}

/*
 * P:  [H][S][J][S]   transition probabilities, J = A^m joint actions
 * R:  [H][S][J][m]   rewards in [0, 1]
 * Outputs (all preallocated by the caller):
 *   states      [K][H]        state visited at each step
 *   theta_used  [K][H][m][A]  strategy each player used at that step (pi^k_{j,h}(. | s^k_h))
 *   Vsnap, Vlsnap [K][m][H][S] V and Vl at the beginning of each episode (only if snap != 0)
 *   V1, Vl1     [K][m]        V_{j,1}(s1) and Vl_{j,1}(s1) at the beginning of each episode
 */
void train(int m, int A, int S, int H, int K, const double *P, const double *R,
           double lam, double c_bonus, double iota, uint64_t seed, int snap,
           int *states, double *theta_used, double *Vsnap, double *Vlsnap, double *V1, double *Vl1) {
    rng_state = seed;
    int J = 1; for (int j = 0; j < m; j++) J *= A;
    size_t nHS = (size_t)H * S;
    int    *N     = calloc((size_t)m * nHS, sizeof(int));
    double *Vt    = malloc((size_t)m * nHS * sizeof(double));
    double *V     = malloc((size_t)m * (H + 1) * S * sizeof(double));
    double *Vlt   = calloc((size_t)m * nHS, sizeof(double));
    double *Vl    = calloc((size_t)m * (H + 1) * S, sizeof(double));
    double *L     = calloc((size_t)m * nHS * A, sizeof(double));
    double *theta = malloc((size_t)m * nHS * A * sizeof(double));
    int *act = malloc(m * sizeof(int));
    double logB = log((double)A);
    double lam_eta = (double)H;                      /* eta_t = gamma_t = sqrt(H log B / (B t)), as in Thm 6, for every lam */

    for (int j = 0; j < m; j++)
        for (int h = 0; h <= H; h++)
            for (int s = 0; s < S; s++) {
                double init = (h < H) ? (double)(H - h) : 0.0;   /* paper: H + 1 - h with h = 1..H */
                V[((size_t)j * (H + 1) + h) * S + s] = init;
                if (h < H) Vt[((size_t)j * H + h) * S + s] = init;
            }
    for (size_t x = 0; x < (size_t)m * nHS * A; x++) theta[x] = 1.0 / A;

    for (int k = 0; k < K; k++) {
        for (int j = 0; j < m; j++) {
            V1[(size_t)k * m + j]  = V[((size_t)j * (H + 1) + 0) * S + 0];
            Vl1[(size_t)k * m + j] = Vl[((size_t)j * (H + 1) + 0) * S + 0];
        }
        if (snap)
            for (int j = 0; j < m; j++)
                for (int h = 0; h < H; h++)
                    for (int s = 0; s < S; s++) {
                        size_t o = (((size_t)k * m + j) * H + h) * S + s;
                        Vsnap[o]  = V[((size_t)j * (H + 1) + h) * S + s];
                        Vlsnap[o] = Vl[((size_t)j * (H + 1) + h) * S + s];
                    }
        int s = 0;                                       /* fixed initial state s1 */
        for (int h = 0; h < H; h++) {
            states[(size_t)k * H + h] = s;
            int joint = 0, mult = 1;
            for (int j = 0; j < m; j++) {               /* independent sampling during training */
                const double *th = &theta[(((size_t)j * H + h) * S + s) * A];
                memcpy(&theta_used[(((size_t)k * H + h) * m + j) * A], th, A * sizeof(double));
                act[j] = sample(th, A);
                joint += act[j] * mult; mult *= A;
            }
            const double *pr = &P[(((size_t)h * S + s) * J + joint) * S];
            int s2 = sample(pr, S);
            const double *rw = &R[(((size_t)h * S + s) * J + joint) * m];
            for (int j = 0; j < m; j++) {
                size_t o = ((size_t)j * H + h) * S + s;
                int t = ++N[o];
                double alpha = (lam + 1.0) / (lam + t);
                double beta = c_bonus * sqrt((double)H * H * H * A * iota / t);
                double vnext = V[((size_t)j * (H + 1) + h + 1) * S + s2];
                double vlnext = Vl[((size_t)j * (H + 1) + h + 1) * S + s2];
                double r = rw[j];
                /* lines 7-8 */
                Vt[o] = (1.0 - alpha) * Vt[o] + alpha * (r + vnext + beta);
                double cap = (double)(H - h);
                V[((size_t)j * (H + 1) + h) * S + s] = Vt[o] < cap ? Vt[o] : cap;
                /* eqs. (10)-(11), analysis only */
                Vlt[o] = (1.0 - alpha) * Vlt[o] + alpha * (r + vlnext - beta);
                Vl[((size_t)j * (H + 1) + h) * S + s] = Vlt[o] > 0.0 ? Vlt[o] : 0.0;
                /* line 9 with FTRL (Algorithm 5) */
                double loss = (H - r - vnext) / H;
                double eta = sqrt(lam_eta * logB / (A * (double)t));
                double gam = eta;
                double *th = &theta[o * A];
                double *Lo = &L[o * A];
                for (int b = 0; b < A; b++) {
                    double lhat = (b == act[j]) ? loss / (th[b] + gam) : 0.0;
                    Lo[b] = (1.0 - alpha) * Lo[b] + alpha * lhat;
                }
                double mn = Lo[0];
                for (int b = 1; b < A; b++) if (Lo[b] < mn) mn = Lo[b];
                double z = 0.0;
                for (int b = 0; b < A; b++) { th[b] = exp(-(eta / alpha) * (Lo[b] - mn)); z += th[b]; }
                for (int b = 0; b < A; b++) th[b] /= z;
            }
            s = s2;
        }
    }
    free(N); free(Vt); free(V); free(Vlt); free(Vl); free(L); free(theta); free(act);
}
