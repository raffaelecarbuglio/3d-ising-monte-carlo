#define _POSIX_C_SOURCE 200809L

#include "z2.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

/* Find a neighbor by coordinates while building the table. */
static int neighbor_index(const GaugeLattice *g, int site, int direction, int step)
{
    int x = site % g->L;
    int y = (site / g->L) % g->L;
    int z = site / (g->L * g->L);
    int coordinates[3] = {x, y, z};

    coordinates[direction] += step;
    if (coordinates[direction] < 0)
        coordinates[direction] += g->L;
    if (coordinates[direction] == g->L)
        coordinates[direction] = 0;

    return (coordinates[2] * g->L + coordinates[1]) * g->L
           + coordinates[0];
}

int z2_create(GaugeLattice *g, int L)
{
    *g = (GaugeLattice){0};

    if (L < 2 || L > Z2_MAX_L) {
        fprintf(stderr, "L must be between 2 and %d.\n", Z2_MAX_L);
        return 0;
    }

    g->L = L;
    g->volume = L * L * L;
    g->links = malloc((size_t)(3 * g->volume) * sizeof(*g->links));
    g->plaquettes = malloc((size_t)(3 * g->volume) * sizeof(*g->plaquettes));
    g->neighbors = malloc((size_t)g->volume * sizeof(*g->neighbors));
    if (g->links == NULL || g->plaquettes == NULL || g->neighbors == NULL) {
        fprintf(stderr, "Not enough memory for the lattice.\n");
        z2_destroy(g);
        return 0;
    }

    for (int site = 0; site < g->volume; site++) {
        for (int direction = 0; direction < 3; direction++) {
            g->neighbors[site][2 * direction] = neighbor_index(g, site, direction, -1);
            g->neighbors[site][2 * direction + 1] = neighbor_index(g, site, direction, 1);
        }
    }
    return 1;
}

void z2_destroy(GaugeLattice *g)
{
    free(g->links);
    free(g->plaquettes);
    free(g->neighbors);
    *g = (GaugeLattice){0};
}

void z2_fill_ordered(GaugeLattice *g)
{
    for (int i = 0; i < 3 * g->volume; i++) {
        g->links[i] = 1;
        g->plaquettes[i] = 1;
    }
}

static void rebuild_plaquettes(GaugeLattice *g)
{
    for (int site = 0; site < g->volume; site++) {
        g->plaquettes[3 * site]     = z2_plaquette(g, site, 1, 2);
        g->plaquettes[3 * site + 1] = z2_plaquette(g, site, 2, 0);
        g->plaquettes[3 * site + 2] = z2_plaquette(g, site, 0, 1);
    }
}

void z2_fill_random(GaugeLattice *g, Pcg32 *rng)
{
    for (int i = 0; i < 3 * g->volume; i++)
        g->links[i] = pcg32_bit(rng) ? 1 : -1;
    rebuild_plaquettes(g);
}

int z2_save_configuration(const char *filename, const GaugeLattice *g, int sweeps)
{
    char temporary[strlen(filename) + sizeof(".tmp.XXXXXX")];
    snprintf(temporary, sizeof(temporary), "%s.tmp.XXXXXX", filename);
    int descriptor = mkstemp(temporary);
    if (descriptor < 0)
        return 0;
    FILE *file = fdopen(descriptor, "w");
    if (file == NULL) {
        close(descriptor);
        remove(temporary);
        return 0;
    }

    int ok = fprintf(file, "L %d\nproduction_sweeps %d\nlinks\n", g->L, sweeps) >= 0;
    for (int i = 0; ok && i < 3 * g->volume; i++)
        ok = fputc(g->links[i] > 0 ? '+' : '-', file) != EOF;
    if (fclose(file) != 0)
        ok = 0;

    /* Keep the previous configuration if the write was interrupted. */
    if (ok && rename(temporary, filename) == 0)
        return 1;
    remove(temporary);
    return 0;
}

int z2_load_configuration(const char *filename, GaugeLattice *g, int *sweeps)
{
    FILE *file = fopen(filename, "r");
    if (file == NULL)
        return 0;

    int L;
    char label[6];
    int ok = fscanf(file, "L %d production_sweeps %d %5s ", &L, sweeps, label) == 3
          && L == g->L && *sweeps >= 0 && strcmp(label, "links") == 0;
    for (int i = 0; ok && i < 3 * g->volume; i++) {
        int sign = fgetc(file);
        ok = sign == '+' || sign == '-';
        g->links[i] = sign == '+' ? 1 : -1;
    }
    ok = ok && fgetc(file) == EOF && !ferror(file);
    fclose(file);
    if (ok)
        rebuild_plaquettes(g);
    return ok;
}

/* Each direction has a pair of entries, backward first and forward second. */
static int neighbor(const GaugeLattice *g, int site, int direction, int step)
{
    int side = step > 0 ? 1 : 0;
    return g->neighbors[site][2 * direction + side];
}

int z2_plaquette(const GaugeLattice *g, int site, int mu, int nu)
{
    int along_mu = neighbor(g, site, mu, 1);
    int along_nu = neighbor(g, site, nu, 1);

    /* The four links around the elementary square in the mu-nu plane.
       A Z2 link has the same value when traversed backwards. */
    return g->links[3 * site + mu]
         * g->links[3 * along_mu + nu]
         * g->links[3 * along_nu + mu]
         * g->links[3 * site + nu];
}

int z2_delta_energy(const GaugeLattice *g, int site, int mu)
{
    int sum = 0;

    for (int nu = 0; nu < 3; nu++) {
        if (nu == mu)
            continue;

        /* Two squares in this plane contain the chosen link.
           The other square starts at site - nu, not at site - mu. */
        int behind = neighbor(g, site, nu, -1);

        sum += z2_plaquette(g, site, mu, nu);
        sum += z2_plaquette(g, behind, mu, nu);
    }

    /* Each affected contribution changes from -P to +P. */
    return 2 * sum;
}

int z2_total_energy(const GaugeLattice *g)
{
    int energy = 0;

    for (int site = 0; site < g->volume; site++) {
        /* Each plaquette is counted once: xy, xz, yz. */
        energy -= z2_plaquette(g, site, 0, 1);
        energy -= z2_plaquette(g, site, 0, 2);
        energy -= z2_plaquette(g, site, 1, 2);
    }
    return energy;
}

static inline void propose_flip(GaugeLattice *g, int site, int mu,
                                const double probability[3], Pcg32 *rng,
                                SweepResult *result)
{
    result->proposed++;
    /* The link borders two squares in each of the mu-nu and mu-rho planes.
       A square's index uses the direction perpendicular to its plane. */
    int nu = (mu + 1) % 3;
    int rho = (mu + 2) % 3;
    int squares[4] = {
        3 * site + rho,
        3 * neighbor(g, site, nu, -1) + rho,
        3 * site + nu,
        3 * neighbor(g, site, rho, -1) + nu
    };
    int dE = 0;
    for (int i = 0; i < 4; i++)
        dE += 2 * g->plaquettes[squares[i]];

    if (dE <= 0 || pcg32_uniform(rng) < probability[dE / 4]) {
        g->links[3 * site + mu] *= -1;
        for (int i = 0; i < 4; i++)
            g->plaquettes[squares[i]] *= -1;
        result->accepted++;
    }
}

SweepResult z2_metropolis_sweep(GaugeLattice *g, const double probability[3],
                                double proposal_probability, Pcg32 *rng)
{
    SweepResult result = {0, 0};

    /* Select the proposal rule once per sweep, keeping the same link order. */
    if (proposal_probability == 1.0) {
        for (int site = 0; site < g->volume; site++) {
            /* Constant directions let the compiler simplify the plaquette indices. */
            propose_flip(g, site, 0, probability, rng, &result);
            propose_flip(g, site, 1, probability, rng, &result);
            propose_flip(g, site, 2, probability, rng, &result);
        }
    } else if (proposal_probability == 0.5) {
        /* Preserve the original random stream for the default probability. */
        for (int site = 0; site < g->volume; site++) {
            for (int mu = 0; mu < 3; mu++) {
                if (pcg32_bit(rng))
                    propose_flip(g, site, mu, probability, rng, &result);
            }
        }
    } else {
        for (int site = 0; site < g->volume; site++) {
            for (int mu = 0; mu < 3; mu++) {
                if (pcg32_uniform(rng) < proposal_probability)
                    propose_flip(g, site, mu, probability, rng, &result);
            }
        }
    }
    return result;
}
