# Code for On deformations of McNulty-Weigert and other matrices

These scripts accompany 025.tex. They were checked with Python 3.12, NumPy 2.3.5 and SymPy 1.14.0. Run the scripts from this folder with Python 3.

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

The order-10 and order-14 calculations import linear algebra routines from `order14_linear.py`. All checks other than the catalogue can run offline. To run the catalogue check offline, pass the downloaded file as an argument, for example `python3 catalogue.py /path/to/BH-10-10.txt`. [Aalto catalogue file](https://wiki.aalto.fi/download/attachments/120482261/BH-10-10.txt?api=v2&modificationDate=1499265160349&version=1)
