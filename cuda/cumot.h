#pragma once
#ifdef __cplusplus
extern "C" {
#endif
int cumot_k1(int m, int n, const double *x, const double *y,
    const double *logmu, const double *lognu, const double *phi,
    const double *psi, const double *h, int cost, double cost_scale,
    double eps, double *s_col, double *s_row);
int cumot_k4(int m, int n, const double *x, const double *y,
    const double *mu, const double *nu, const double *phi,
    const double *psi, const double *h, int cost, double cost_scale,
    double eps, double *out7);
int cumot_k3(int m, int n, const double *x, const double *y,
    const double *mu, const double *nu, const double *A, const double *H,
    int cost, double cost_scale, double *out2);
int cumot_sista(int m, int n, const double *x, const double *y,
    const double *mu, const double *nu, int cost, double cost_scale,
    double eps, int max_sweeps, double tol, int check_every,
    double *phi, double *psi, double *h, double *out8);
int cumot_k2(int m, int n, const double *x, const double *y,
    const double *mu, const double *nu, const double *phi,
    const double *psi, const double *h, int cost, double cost_scale,
    double eps, double *out3m);
int cumot_newton_sista(int m, int n, const double *x, const double *y,
    const double *mu, const double *nu, int cost, double cost_scale,
    double eps, int max_sweeps, double tol, int check_every,
    double *phi, double *psi, double *h, double *out9);
#ifdef __cplusplus
}
#endif
