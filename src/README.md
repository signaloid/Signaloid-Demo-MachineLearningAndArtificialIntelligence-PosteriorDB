# Source code

## main.c
Entry point. It parses the command-line arguments, calls the UxHw or the
Monte Carlo kernel, and prints the results.

## kernel.c/h
These define the output layout and contain the kernel entry points
`calculateOutputUxHw()` and `calculateOutputMonteCarlo()`, which dispatch on
the selected output.

## posteriordb-benchmarks.c/h
These define the benchmark result type, the benchmark names, and the tables
that map each output to its UxHw and Monte Carlo kernel.

## posteriordb-eightSchools.c, posteriordb-wellsDist.c, posteriordb-arK.c, posteriordb-arma11.c, posteriordb-radon.c, posteriordb-gmm.c
One file per benchmark. Each holds the benchmark's data and model from
PosteriorDB, its UxHw kernel (`UxHwDoubleBayesLaplace`), and its Monte Carlo
kernel (Laplace importance sampling).

## posteriordb-distributions.c/h
Log densities, the numerical Laplace approximation that the Monte Carlo
kernels use as their proposal, and the helper that turns a log-likelihood
into the width of a Gaussian for `UxHwDoubleBayesLaplace`.

## posteriordb-random.c/h
Random draws for the Monte Carlo kernels, and the resampling step that turns
weighted importance samples into one posterior sample.


## utilities.c/h
These contain utility methods for parsing, setting, and reporting
the usage of demo-specific command-line arguments of C/C++ demo applications,
and the names and descriptions of the outputs.
These methods call similar methods from `common.c` for handling
command-line arguments common to all of our C/C++ demo applications.

## common.c/h
These contain utility methods for parsing, setting, and reporting
the usage of command-line arguments common to all of our C/C++ demo applications,
as well as other methods that we commonly use across our
C/C++ demo applications, e.g., standard methods for I/O handling. These
source files are symlinks to the original files contained in the repository
[Signaloid-Demo-CommonUtilityRoutines](https://github.com/signaloid/Signaloid-Demo-CommonUtilityRoutines)
which is included as a submodule in `submodules/common`.

## uxhw.c/h
These contain methods that implement the probabilistic versions of the methods
in the UxHw API (e.g., `UxHwDoubleGaussDist`) and uses the GNU Scientific Library (GSL)
random number generators to achieve that. This allows building our C/C++ demo applications
natively (i.e., on conventional architectures) and running native Monte Carlo evaluations
of our C/C++ demo applications without modifying the source code.
These source files are symlinks to the original files and are contained in the repository
[Signaloid-Demo-UxHwCompatibilityForNativeExecution](https://github.com/signaloid/Signaloid-Demo-UxHwCompatibilityForNativeExecution)
which is included as a submodule in `submodules/compat`.

## config.mk
Signaloid cores use this file to identify the source codes they will use when
building the C/C++ demo application.

# To Build Natively on Non-Signaloid Platforms
From the repository root, run:
```
make local-build
```
This builds the executable `demo-native-mc`. See the top-level `README.md`
for the prerequisites on Linux and macOS.
