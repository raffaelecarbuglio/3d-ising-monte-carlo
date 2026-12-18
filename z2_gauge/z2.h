#ifndef Z2_H
#define Z2_H

#include "rng.h"

/* This bound keeps 3 * L^3 and the total energy inside a signed int. */
#define Z2_MAX_L 512

typedef struct {
    int L;
    int volume;      /* L^3 sites */
    int *links;      /* links[3 * site + mu], mu = 0, 1, 2 */
    signed char *plaquettes;  /* Three signs per site, in the yz, zx, xy planes. */
    int (*neighbors)[6];  /* One row per site: -x, +x, -y, +y, -z, +z. */
} GaugeLattice;

typedef struct {
    int proposed;    /* attempted flips, excluding skipped links */
    int accepted;
} SweepResult;

int z2_create(GaugeLattice *g, int L);
void z2_destroy(GaugeLattice *g);
void z2_fill_ordered(GaugeLattice *g);
void z2_fill_random(GaugeLattice *g, Pcg32 *rng);
int z2_save_configuration(const char *filename, const GaugeLattice *g, int sweeps);
int z2_load_configuration(const char *filename, GaugeLattice *g, int *sweeps);

/* site = (z * L + y) * L + x; mu and nu are distinct directions. */
int z2_plaquette(const GaugeLattice *g, int site, int mu, int nu);
int z2_delta_energy(const GaugeLattice *g, int site, int mu);
int z2_total_energy(const GaugeLattice *g);
/* probability[dE / 4] gives the acceptance probability for dE = 4 or 8. */
SweepResult z2_metropolis_sweep(GaugeLattice *g, const double probability[3],
                                double proposal_probability, Pcg32 *rng);

#endif
