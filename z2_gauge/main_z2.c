#include "z2.h"

#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    int L;
    double beta;
    double proposal_probability;
    int n_therm;
    int n_sweeps;
    int measure_every;
    int seed;
    char start[16];
    char config_file[512];
    char data_file[512];
} Parameters;

/* Keep the same simple, fixed-order input format as the Ising example. */
static int read_input(const char *filename, Parameters *p)
{
    FILE *file = fopen(filename, "r");
    char extra;

    if (file == NULL) {
        fprintf(stderr, "Cannot open input file '%s'.\n", filename);
        return 0;
    }

    int fields = fscanf(file,
                        " L = %d beta = %lf n_therm = %d n_sweeps = %d"
                        " measure_every = %d seed = %d start = %15s"
                        " config_file = %511s data_file = %511s",
                        &p->L, &p->beta, &p->n_therm, &p->n_sweeps,
                        &p->measure_every, &p->seed, p->start, p->config_file, p->data_file);
    /* Old inputs end at data_file and use the original fair coin. */
    p->proposal_probability = 0.5;
    int trailing = fscanf(file, " %c", &extra);
    if (trailing == 1) {
        ungetc(extra, file);
        if (fscanf(file, " proposal_probability = %lf", &p->proposal_probability) == 1)
            trailing = fscanf(file, " %c", &extra);
    }
    int read_error = ferror(file);
    int close_error = fclose(file);

    if (fields != 9 || trailing != EOF || read_error || close_error != 0) {
        fprintf(stderr, "Invalid input format; use z2_gauge/input_example.dat as a model.\n");
        return 0;
    }
    if (p->L < 2 || p->L > Z2_MAX_L) {
        fprintf(stderr, "L must be between 2 and %d.\n", Z2_MAX_L);
        return 0;
    }
    if (!isfinite(p->beta) || p->beta < 0.0) {
        fprintf(stderr, "beta must be finite and nonnegative.\n");
        return 0;
    }
    if (!(p->proposal_probability > 0.0 && p->proposal_probability <= 1.0)) {
        fprintf(stderr, "Require 0 < proposal_probability <= 1.\n");
        return 0;
    }
    if (p->beta == 0.0 && p->proposal_probability == 1.0) {
        fprintf(stderr, "At beta=0, proposing every link freezes the plaquettes.\n");
        return 0;
    }
    if (p->n_therm < 0 || p->n_sweeps <= 0 || p->measure_every <= 0
        || p->measure_every > p->n_sweeps || p->seed < 0) {
        fprintf(stderr,
                "Require n_therm >= 0, n_sweeps > 0, seed >= 0, and\n"
                "1 <= measure_every <= n_sweeps.\n");
        return 0;
    }
    if (strcmp(p->start, "ordered") != 0 && strcmp(p->start, "random") != 0
        && strcmp(p->start, "restart") != 0) {
        fprintf(stderr, "start must be ordered, random or restart.\n");
        return 0;
    }
    if (strcmp(p->config_file, p->data_file) == 0) {
        fprintf(stderr, "config_file and data_file must differ.\n");
        return 0;
    }
    return 1;
}

static int run_simulation(const Parameters *p)
{
    const int save_every = 100000;  /* Production sweeps. */
    const int flush_every = 1024;  /* Measured rows, not sweeps. */
    /* The only positive flip costs are 4 and 8, and beta is fixed for the run. */
    const double probability[3] = {1.0, exp(-4.0 * p->beta), exp(-8.0 * p->beta)};
    GaugeLattice g;
    Pcg32 rng;
    long long proposed = 0;
    long long accepted = 0;
    int ok = 1;
    int previous_sweeps = 0;

    if (!z2_create(&g, p->L))
        return 0;

    pcg32_seed(&rng, p->seed);
    if (strcmp(p->start, "ordered") == 0)
        z2_fill_ordered(&g);
    else if (strcmp(p->start, "random") == 0)
        z2_fill_random(&g, &rng);
    else if (!z2_load_configuration(p->config_file, &g, &previous_sweeps)
             || previous_sweeps > INT_MAX - p->n_sweeps) {
        fprintf(stderr, "Cannot restart from '%s'; check L and the sweep count.\n",
                p->config_file);
        z2_destroy(&g);
        return 0;
    }

    /* C11 exclusive creation protects previous measurements. */
    FILE *data = fopen(p->data_file, "wx");
    if (data == NULL) {
        fprintf(stderr,
                "Cannot create '%s'; choose a new name if it already exists.\n",
                p->data_file);
        z2_destroy(&g);
        return 0;
    }

    if (fprintf(data,
                "# Pure Z2 gauge model, 3D, periodic boundaries, coupling J=1\n"
                "# E = -sum_p P_p; probability proportional to exp(-beta*E)\n"
                "# L = %d\n# beta = %.17g\n# seed = %d\n# start = %s\n"
                "# n_therm = %d\n# n_sweeps = %d\n# measure_every = %d\n"
                "# initial_sweep = %d\n"
                "# proposal_probability = %.17g\n"
                "# sweep: one pass over 3*L^3 links\n"
                "# measurement row k (starting at 1) is production sweep initial_sweep + k*measure_every\n"
                "# columns: total_energy\n",
                p->L, p->beta, p->seed, p->start,
                p->n_therm, p->n_sweeps, p->measure_every, previous_sweeps,
                p->proposal_probability) < 0
        || fflush(data) != 0) {
        fprintf(stderr, "Cannot write the data header.\n");
        fclose(data);
        z2_destroy(&g);
        return 0;
    }

    printf("L=%d, beta=%.8g, start=%s, seed=%d\n",
           p->L, p->beta, p->start, p->seed);
    printf("Thermalisation: %d sweeps.\n", p->n_therm);
    fflush(stdout);
    for (int sweep = 0; sweep < p->n_therm; sweep++)
        z2_metropolis_sweep(&g, probability, p->proposal_probability, &rng);

    printf("Production: %d sweeps, measurement every %d.\n",
           p->n_sweeps, p->measure_every);
    fflush(stdout);
    for (int sweep = 0; sweep < p->n_sweeps; sweep++) {
        SweepResult result =
            z2_metropolis_sweep(&g, probability, p->proposal_probability, &rng);
        if (p->proposal_probability == 1.0 && result.proposed != 3 * g.volume) {
            fprintf(stderr, "Expected one flip proposal per link.\n");
            ok = 0;
            break;
        }
        proposed += result.proposed;
        accepted += result.accepted;

        int production_sweep = sweep + 1;
        if (production_sweep % p->measure_every == 0) {
            int energy = z2_total_energy(&g);
            int row = production_sweep / p->measure_every;

            if (fprintf(data, "%d\n", energy) < 0
                || (row % flush_every == 0 && fflush(data) != 0)) {
                fprintf(stderr, "Error writing measurements.\n");
                ok = 0;
                break;
            }
        }

        if (production_sweep % save_every == 0 || production_sweep == p->n_sweeps) {
            int total_sweeps = previous_sweeps + production_sweep;
            if (fflush(data) != 0 || !z2_save_configuration(p->config_file, &g, total_sweeps)) {
                fprintf(stderr, "Cannot save configuration '%s'.\n", p->config_file);
                ok = 0;
                break;
            }
        }
    }

    if (fclose(data) != 0) {
        fprintf(stderr, "Error closing the data file.\n");
        ok = 0;
    }
    z2_destroy(&g);

    if (ok) {
        double acceptance = proposed > 0 ? (double)accepted / proposed : 0.0;
        printf("Production proposals: %lld\n", proposed);
        printf("Production acceptance: %.6f\n", acceptance);
        printf("Done. Measurements: %s\n", p->data_file);
    }
    return ok;
}

int main(int argc, char **argv)
{
    Parameters p;

    if (argc != 2) {
        fprintf(stderr, "Usage: %s input.dat\n", argv[0]);
        return EXIT_FAILURE;
    }
    if (!read_input(argv[1], &p) || !run_simulation(&p))
        return EXIT_FAILURE;
    return EXIT_SUCCESS;
}
