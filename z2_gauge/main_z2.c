#define _POSIX_C_SOURCE 200809L

#include "z2.h"

#include <inttypes.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

enum { DATA_PATH_SIZE = 512, CHECKPOINT_PATH_SIZE = DATA_PATH_SIZE + sizeof(".checkpoint") };

typedef struct {
    int L;
    double beta;
    int n_therm;
    int n_sweeps;
    int measure_every;
    int seed;
    char start[16];
    char data_file[DATA_PATH_SIZE];
    uint64_t input_hash;
} Parameters;

typedef struct {
    int sweep;  /* Negative during thermalisation, zero at the start of production. */
    long long proposed;
    long long accepted;
    Pcg32 rng;
} Progress;

/* Keep the same simple, fixed-order input format as the Ising example. */
static int read_input(const char *filename, Parameters *p)
{
    FILE *file = fopen(filename, "r");
    char extra;

    if (file == NULL) {
        fprintf(stderr, "Cannot open input file '%s'.\n", filename);
        return 0;
    }

    /* FNV-1a binds the checkpoint to the original input. */
    p->input_hash = UINT64_C(14695981039346656037);
    for (int byte; (byte = fgetc(file)) != EOF; )
        p->input_hash = (p->input_hash ^ (unsigned)byte) * UINT64_C(1099511628211);
    if (ferror(file) || fseek(file, 0, SEEK_SET) != 0) {
        fclose(file);
        return 0;
    }

    int fields = fscanf(file,
                        " L = %d beta = %lf n_therm = %d n_sweeps = %d"
                        " measure_every = %d seed = %d start = %15s"
                        " data_file = %511s",
                        &p->L, &p->beta, &p->n_therm, &p->n_sweeps,
                        &p->measure_every, &p->seed, p->start, p->data_file);
    int trailing = fscanf(file, " %c", &extra);
    int read_error = ferror(file);
    int close_error = fclose(file);

    if (fields != 8 || trailing != EOF || read_error || close_error != 0) {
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
    if (p->n_therm < 0 || p->n_sweeps <= 0 || p->measure_every <= 0
        || p->measure_every > p->n_sweeps || p->seed < 0) {
        fprintf(stderr,
                "Require n_therm >= 0, n_sweeps > 0, seed >= 0, and\n"
                "1 <= measure_every <= n_sweeps.\n");
        return 0;
    }
    if (strcmp(p->start, "ordered") != 0 && strcmp(p->start, "random") != 0) {
        fprintf(stderr, "start must be ordered or random.\n");
        return 0;
    }
    return 1;
}

static int save_checkpoint(const char *path, uint64_t input_hash, FILE *data,
                           const GaugeLattice *g, const Progress *run)
{
    char temporary[CHECKPOINT_PATH_SIZE + sizeof(".tmp")];
    snprintf(temporary, sizeof(temporary), "%s.tmp", path);
    if (fflush(data) != 0)
        return 0;
    off_t offset = ftello(data);
    if (offset < 0)
        return 0;

    FILE *file = fopen(temporary, "w");
    if (file == NULL)
        return 0;
    int ok = fprintf(file, "Z2-1 %" PRIu64 " %jd %d %lld %lld\n"
                     "%" PRIu64 " %" PRIu64 " %d %a\n",
                     input_hash, (intmax_t)offset, run->sweep, run->proposed,
                     run->accepted, run->rng.state, run->rng.increment,
                     run->rng.has_gaussian, run->rng.saved_gaussian) >= 0;
    for (int i = 0; ok && i < 3 * g->volume; i++)
        ok = fputc(g->links[i] > 0 ? '+' : '-', file) != EOF;
    if (fclose(file) != 0)
        ok = 0;

    /* Replace the old checkpoint only after the new one is complete. */
    return ok && rename(temporary, path) == 0;
}

static int load_checkpoint(const char *path, const Parameters *p, FILE *data,
                           GaugeLattice *g, Progress *run)
{
    FILE *file = fopen(path, "r");
    if (file == NULL)
        return 0;

    uint64_t input_hash;
    intmax_t offset;
    int ok = fscanf(file, "Z2-1 %" SCNu64 " %jd %d %lld %lld"
                    " %" SCNu64 " %" SCNu64 " %d %la ",
                    &input_hash, &offset, &run->sweep, &run->proposed,
                    &run->accepted, &run->rng.state, &run->rng.increment,
                    &run->rng.has_gaussian, &run->rng.saved_gaussian) == 9
          && input_hash == p->input_hash && offset > 0
          && run->sweep >= -p->n_therm && run->sweep <= p->n_sweeps;
    for (int i = 0; ok && i < 3 * g->volume; i++) {
        int sign = fgetc(file);
        ok = sign == '+' || sign == '-';
        g->links[i] = sign == '+' ? 1 : -1;
    }
    ok = ok && fgetc(file) == EOF && !ferror(file);
    fclose(file);
    if (!ok || fseeko(data, 0, SEEK_END) != 0 || ftello(data) < offset)
        return 0;

    z2_rebuild_plaquettes(g);
    /* Roll back any measurements written after the checkpoint. */
    return fseeko(data, (off_t)offset, SEEK_SET) == 0
        && ftruncate(fileno(data), (off_t)offset) == 0;
}

static int write_header(FILE *data, const Parameters *p)
{
    return fprintf(data,
                "# Pure Z2 gauge model, 3D, periodic boundaries, coupling J=1\n"
                "# E = -sum_p P_p; probability proportional to exp(-beta*E)\n"
                "# L = %d\n# beta = %.17g\n# seed = %d\n# start = %s\n"
                "# n_therm = %d\n# n_sweeps = %d\n# measure_every = %d\n"
                "# sweep: one pass over 3*L^3 links; 50%% chance to propose a flip\n"
                "# measurement row k (starting at 1) is production sweep k*measure_every\n"
                "# columns: total_energy\n",
                p->L, p->beta, p->seed, p->start,
                p->n_therm, p->n_sweeps, p->measure_every) >= 0
        && fflush(data) == 0;
}

static int run_simulation(const Parameters *p, int resume)
{
    const int flush_every = 1024;  /* Measured rows, not sweeps. */
    const int checkpoint_every = 100000;
    const double probability[3] = {1.0, exp(-4.0 * p->beta), exp(-8.0 * p->beta)};
    char checkpoint[CHECKPOINT_PATH_SIZE];
    snprintf(checkpoint, sizeof(checkpoint), "%s.checkpoint", p->data_file);
    if (!resume && access(checkpoint, F_OK) == 0) {
        fprintf(stderr, "Checkpoint '%s' exists; use --resume or choose a new data file.\n",
                checkpoint);
        return 0;
    }
    GaugeLattice g;
    Progress run = {.sweep = -p->n_therm};

    if (!z2_create(&g, p->L))
        return 0;

    /* Exclusive creation protects previous measurements on a fresh run. */
    FILE *data = fopen(p->data_file, resume ? "r+" : "wx");
    if (data == NULL) {
        perror(p->data_file);
        z2_destroy(&g);
        return 0;
    }

    int ok;
    if (resume) {
        ok = load_checkpoint(checkpoint, p, data, &g, &run);
        if (ok)
            printf("Resuming at sweep %d.\n", run.sweep);
        else
            fprintf(stderr, "Cannot resume from '%s'; check the input and data file.\n",
                    checkpoint);
    } else {
        pcg32_seed(&run.rng, p->seed);
        if (strcmp(p->start, "ordered") == 0)
            z2_fill_ordered(&g);
        else
            z2_fill_random(&g, &run.rng);
        ok = write_header(data, p);
        if (!ok)
            fprintf(stderr, "Cannot write the data header.\n");
    }

    printf("L=%d, beta=%.8g, start=%s, seed=%d\n",
           p->L, p->beta, p->start, p->seed);
    printf("Thermalisation: %d sweeps. Production: %d sweeps, measurement every %d.\n",
           p->n_therm, p->n_sweeps, p->measure_every);
    fflush(stdout);
    while (ok && run.sweep < p->n_sweeps) {
        SweepResult result = z2_metropolis_sweep(&g, probability, &run.rng);
        int sweep = ++run.sweep;
        if (sweep > 0) {
            run.proposed += result.proposed;
            run.accepted += result.accepted;

            if (sweep % p->measure_every == 0) {
                int row = sweep / p->measure_every;
                ok = fprintf(data, "%d\n", z2_total_energy(&g)) >= 0
                  && (row % flush_every != 0 || fflush(data) == 0);
                if (!ok)
                    fprintf(stderr, "Error writing measurements.\n");
            }
        }
        if (ok && (sweep % checkpoint_every == 0 || sweep == p->n_sweeps)) {
            ok = save_checkpoint(checkpoint, p->input_hash, data, &g, &run);
            if (!ok)
                fprintf(stderr, "Cannot save checkpoint '%s'.\n", checkpoint);
        }
    }

    if (fclose(data) != 0) {
        fprintf(stderr, "Error closing the data file.\n");
        ok = 0;
    }
    z2_destroy(&g);

    if (ok) {
        double acceptance = run.proposed > 0 ? (double)run.accepted / run.proposed : 0.0;
        printf("Production acceptance: %.6f\n", acceptance);
        printf("Done. Measurements: %s\n", p->data_file);
    }
    return ok;
}

int main(int argc, char **argv)
{
    Parameters p;

    int resume = argc == 3 && strcmp(argv[2], "--resume") == 0;
    if (argc != 2 && !resume) {
        fprintf(stderr, "Usage: %s input.dat [--resume]\n", argv[0]);
        return EXIT_FAILURE;
    }
    if (!read_input(argv[1], &p) || !run_simulation(&p, resume))
        return EXIT_FAILURE;
    return EXIT_SUCCESS;
}
