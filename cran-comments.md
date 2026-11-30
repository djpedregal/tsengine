## Resubmission

This is a resubmission of a new package. The incoming pre-tests on Debian
(clang 23) gave a WARNING:

    qnpp.cpp:376:9: warning: using integer absolute value function 'abs'
    when argument is of floating point type [-Wabsolute-value]

(and the same at line 469). Fixed: both calls are now `std::abs()`. The
only other changes are a missing `#include <numeric>` (for `std::gcd`) in
`modelspec.cpp` and a `skip_on_cran()` on one test comparing optimizers,
whose outcome depends on the platform.

## Test environments

* local: Windows 11 x64, R 4.6.2 (ucrt), Rtools45 (GCC 14.3.0)
* win-builder: R-devel and R-release (R 4.6.2)

## R CMD check results

0 errors | 0 warnings | 1 note

* checking CRAN incoming feasibility ... NOTE
  New submission

  Possibly misspelled words in DESCRIPTION: Gómez, Hyndman, Khandakar,
  Liu, Maravall (win-builder lists "mez" for "Gómez"). These are
  authors' surnames in the cited references (Chen and Liu; Hyndman and
  Khandakar; Gómez and Maravall), not misspellings.

## Notes

* The C++ sources need C++17 (`CXX_STD = CXX17`, `SystemRequirements:
  C++17`) and link to R's own BLAS/LAPACK through RcppArmadillo.
* `tsexplorer` (on CRAN) is only suggested: the vignette chunks that use
  it are skipped when it is not installed.
