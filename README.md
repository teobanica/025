# On deformations of McNulty-Weigert and other matrices

**Banica and Codex** (November 2026)

This repository contains the 50-page preprint, its LaTeX source and the Python programs used to verify the computations.

## Summary

The defect counts the directions allowed by the linearized Hadamard equations after the first row and column have been fixed. How many of these directions come from actual deformations? We study this question for the McNulty-Weigert matrices constructed from mutually unbiased bases in prime dimension.

- **Order 10.** The matrix $H_5$ has defect $8$ and dephased local dimension $4$. We find $4$ entries whose phases can be prescribed independently. Each choice has finitely many nearby labeled completions. For a generic choice, exactly $27$ of them have a nontrivial permutation symmetry.
- **Analytic families.** For outer matrix $F_2$ and $4$ distinct labels with square cross-ratio, we construct $p^2+2$ real analytic families of dimension $p-1$ with distinct tangent spaces. Every first-order deformation extends through order $2$.
- **Defect and isolation.** For outer matrix $F_2$, a rectangle partition function gives the defect. The matrix is isolated precisely when its entrywise square is Hadamard. For outer matrix $F_3$ and $6$ distinct labels, we prove isolation for every prime from $5$ to $31$.
- **Fourier products and master matrices.** Diţă deformations of coprime Fourier products preserve the Berezin spectrum. We characterize the projective McNulty-Weigert matrices that admit a master representative.

## Contents

[025.pdf](025.pdf) is the paper and [025.tex](025.tex) is its LaTeX source. The verification programs are in the repository root.

| Run | Calculation |
| --- | --- |
| `python3 catalogue.py` | Reads the 51 order-10 representatives from the authors' Aalto catalogue and verifies the affine lines, ranks and transpose pairs. |
| `python3 mixed_jets.py` | Checks the obstructions in orders 10 and 14 and the order-10 slice and completion tables. |
| `python3 order10_jets.py` | Verifies the first obstruction in degree 6 and the upper bound of 331 components. |
| `python3 order14.py` | Checks the projective directions on the order-14 slice and the obstructions in all 20 directions. |
| `python3 local_symmetries.py` | Enumerates the permutation symmetries and the classes of involutions involving conjugation. |
| `python3 entry_charts.py` | Tests the 4 entry coordinates on all 27 families with permutation symmetry. |
| `python3 real_branches.py` | Checks the real branch and the derivative rank along it. |
| `python3 component_slice.py` | Checks the 5 real slopes and the resultant used for the multiplicity. |
| `python3 symmetry_jets.py` | Verifies a jet with trivial stabilizer through degree 14. |
| `python3 distinct_points.py` | Checks every normalized configuration of 6 distinct labels at the primes from 5 through 31. |

The order-10 and order-14 calculations use the linear algebra routines in [order14_linear.py](order14_linear.py).

## Running the code

The programs were checked with Python 3.12, NumPy 2.3.5 and SymPy 1.14.0. To check the finite-prime isolation result and the 4 entry coordinates at $H_5$, run the following commands from the repository root.

```sh
python3 distinct_points.py
python3 entry_charts.py
```

Only `catalogue.py` needs an external data file. It downloads the 51 representatives from the Aalto catalogue by default. To use a local copy, run `python3 catalogue.py /path/to/BH-10-10.txt`. [Download the catalogue file](https://wiki.aalto.fi/download/attachments/120482261/BH-10-10.txt?api=v2&modificationDate=1499265160349&version=1)
