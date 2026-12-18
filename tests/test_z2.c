#include "z2_gauge/z2.h"

#include <assert.h>
#include <stdio.h>
#include <stdlib.h>

/* Independent coordinate arithmetic, used only to check the geometry. */
static int site_at(int L, int x, int y, int z)
{
    return (((z + L) % L) * L + (y + L) % L) * L + (x + L) % L;
}

static void check_cached_plaquettes(const GaugeLattice *g)
{
    for (int site = 0; site < g->volume; site++) {
        assert(g->plaquettes[3 * site]     == z2_plaquette(g, site, 1, 2));
        assert(g->plaquettes[3 * site + 1] == z2_plaquette(g, site, 2, 0));
        assert(g->plaquettes[3 * site + 2] == z2_plaquette(g, site, 0, 1));
    }
}

static void test_geometry(int L)
{
    GaugeLattice g;
    Pcg32 rng;
    int created = z2_create(&g, L);
    assert(created);

    z2_fill_ordered(&g);
    check_cached_plaquettes(&g);
    assert(z2_total_energy(&g) == -3 * g.volume);
    g.links[0] = -1;
    assert(z2_total_energy(&g) == -3 * g.volume + 8);

    pcg32_seed(&rng, 1234 + L);
    z2_fill_random(&g, &rng);
    check_cached_plaquettes(&g);
    const double probability[3] = {1.0, 0.3, 0.09};
    for (int sweep = 0; sweep < 10; sweep++) {
        SweepResult result = z2_metropolis_sweep(&g, probability, &rng);
        assert(result.proposed == 3 * g.volume);
        assert(result.accepted <= result.proposed);
        check_cached_plaquettes(&g);
    }

    /* Check every link, including all links crossing periodic boundaries. */
    for (int site = 0; site < g.volume; site++) {
        for (int mu = 0; mu < 3; mu++) {
            int before = z2_total_energy(&g);
            int dE = z2_delta_energy(&g, site, mu);
            assert(dE >= -8 && dE <= 8 && dE % 4 == 0);

            g.links[3 * site + mu] *= -1;
            assert(z2_total_energy(&g) - before == dE);
            g.links[3 * site + mu] *= -1;
        }
    }

    /* A gauge transformation flips the six links touching one site.
       Check each plaquette, rather than only the total energy. */
    int planes[3][2] = {{0, 1}, {0, 2}, {1, 2}};
    int *before = malloc((size_t)(3 * g.volume) * sizeof(*before));
    assert(before != NULL);

    for (int site = 0; site < g.volume; site++) {
        for (int plane = 0; plane < 3; plane++)
            before[3 * site + plane] =
                z2_plaquette(&g, site, planes[plane][0], planes[plane][1]);
    }

    for (int z = 0; z < L; z++) {
        for (int y = 0; y < L; y++) {
            for (int x = 0; x < L; x++) {
                int site = site_at(L, x, y, z);
                int incoming[3] = {site_at(L, x - 1, y, z),
                                   site_at(L, x, y - 1, z),
                                   site_at(L, x, y, z - 1)};
                for (int mu = 0; mu < 3; mu++) {
                    g.links[3 * site + mu] *= -1;
                    g.links[3 * incoming[mu] + mu] *= -1;
                }

                for (int other = 0; other < g.volume; other++) {
                    for (int plane = 0; plane < 3; plane++)
                        assert(z2_plaquette(&g, other, planes[plane][0],
                                            planes[plane][1])
                               == before[3 * other + plane]);
                }
            }
        }
    }
    free(before);
    z2_destroy(&g);
    printf("PASS: ordered energy, local energy changes, gauge symmetry (L=%d).\n", L);
}

/* With every proposal accepted, each link flips exactly once in a pass. */
static void test_full_sweep(void)
{
    GaugeLattice g;
    Pcg32 rng;
    int created = z2_create(&g, 3);
    assert(created);
    pcg32_seed(&rng, 91234);
    z2_fill_ordered(&g);
    const double probability[3] = {1.0, 1.0, 1.0};
    SweepResult result = z2_metropolis_sweep(&g, probability, &rng);
    assert(result.proposed == 3 * g.volume);
    assert(result.accepted == result.proposed);
    for (int i = 0; i < 3 * g.volume; i++)
        assert(g.links[i] == -1);
    check_cached_plaquettes(&g);
    z2_destroy(&g);
    puts("PASS: one proposal per link in a full sweep.");
}

int main(void)
{
    test_geometry(2);
    test_geometry(3);
    test_geometry(4);
    test_full_sweep();
    return EXIT_SUCCESS;
}
