## Submission

This is a new submission.

## Test environments

* local: Windows 11 x64, R 4.6.0 (ucrt), Rtools45 (GCC 14.3.0)
* win-builder: R-devel and R-release (R 4.6.2)

## R CMD check results

0 errors | 0 warnings | 1 note

* checking CRAN incoming feasibility ... NOTE
  New submission

  Possibly misspelled words in DESCRIPTION: Hyndman, Khandakar, Liu,
  Maravall, mez. These are authors' surnames in the cited references
  (Chen and Liu; Hyndman and Khandakar; Gómez and Maravall -- "mez" is
  the end of "Gómez"), not misspellings.

## Notes

* The C++ sources need C++17 (`CXX_STD = CXX17`, `SystemRequirements:
  C++17`) and link to R's own BLAS/LAPACK through RcppArmadillo.
* `tsexplorer` (on CRAN) is only suggested: the vignette chunks that use
  it are skipped when it is not installed.
