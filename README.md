[<img src="https://assets.signaloid.io/add-to-signaloid-cloud-logo-dark-latest.png#gh-dark-mode-only" alt="[Add to signaloid.io]" height="30">](https://signaloid.io/repositories?connect=https://github.com/signaloid/Signaloid-Demo-MachineLearningAndArtificialIntelligence-PosteriorDB#gh-dark-mode-only)
[<img src="https://assets.signaloid.io/add-to-signaloid-cloud-logo-light-latest.png#gh-light-mode-only" alt="[Add to signaloid.io]" height="30">](https://signaloid.io/repositories?connect=https://github.com/signaloid/Signaloid-Demo-MachineLearningAndArtificialIntelligence-PosteriorDB#gh-light-mode-only)

# PosteriorDB Bayesian Inference Benchmarks

A Bayesian inference benchmarking application implementing six models from PosteriorDB[^1], comparing the posterior that the Signaloid UxHw acceleration platform computes in one distribution-enabled execution against importance-sampling Monte Carlo on conventional CPUs.

## Overview

Bayesian inference is the task of updating a parameter's prior distribution $p(\theta)$ into a posterior $p(\theta \mid y)$ given observed data $y$, via Bayes' rule:

$$p(\theta \mid y) = \frac{p(y \mid \theta) p(\theta)}{\int p(y \mid \theta') p(\theta') \, d\theta'}.$$

PosteriorDB[^1] is a curated benchmark suite of canonical Bayesian models — eight schools, AR/ARMA time series, GLMs, mixtures, hidden Markov models, etc. — paired with Stan-validated reference posteriors for evaluating the accuracy of inference algorithms. This application implements six of those models so that approximate inference algorithms can be compared on a common ground truth.

Traditional Bayesian inference for non-conjugate posteriors uses Monte Carlo methods (importance sampling, MCMC, HMC) that generate thousands to millions of posterior samples to characterize the distribution. When running on the Signaloid UxHw acceleration platform, the application replaces sampling with the `UxHwDoubleBayesLaplace` primitive[^4], which propagates the entire posterior distribution through one forward pass and returns it as a single distributional value.

### Two computation paths

The application implements every model via two independent paths:

- **Native Monte Carlo** (`-M N`, on conventional hardware): a generic Laplace-importance-sampling routine — numerical mode-finding plus a finite-difference Hessian on the log-posterior, then $S = 100$ inner samples ($S = 10$ for Wells Distance) drawn from the Laplace proposal and self-normalized-importance-resampled. Each of the $N$ outer iterations writes one resampled $\theta$ to `data.out`. After $N$ iterations, `data.out` holds $N$ approximate posterior draws, the reference for the UxHw result.
- **UxHw single-shot** (the default, without `-M`, when running on the Signaloid UxHw acceleration platform): a single program execution calls `UxHwDoubleBayesLaplace`, which computes $p(\theta \mid y) \propto p(\theta) \cdot p(y \mid \theta)$ across the support of its prior argument, with no sampling, and returns the posterior as one distributional value.

Most models have more than one unknown, but `BayesLaplace` accepts a single scalar prior, so the UxHw path reduces every benchmark to a one-dimensional problem on a primary parameter — either by analytic marginalization of the nuisance variables, by plugging them at sensible fixed values, or by substituting a data-driven proxy. The same fixed-nuisance reductions are applied to the MC path so the two posteriors are directly comparable.

### Benchmarks

| `-S` | Benchmark | Type | UxHw strategy |
|------|-----------|------|---------------|
| 0 | Eight Schools | Conjugate (closed-form Normal posterior) | BLUE collapse → `BayesLaplace` with closed-form sufficient statistic |
| 1 | Wells Distance | Bernoulli-logistic | Exact likelihood $\log G_1 - \log G_2$ with Gamma-distributed $G_1, G_2$ → `BayesLaplace`, with the prior as the statistical model |
| 2 | AR(K) | Conjugate | Observations via `UxHwDoubleDistFromSamples` → `BayesLaplace` |
| 3 | ARMA(1,1) | Conjugate | Observations via `UxHwDoubleDistFromSamples` → `BayesLaplace` |
| 4 | Radon | Conjugate (after analytic county-effect marginalization) | Observations via `UxHwDoubleDistFromSamples` → `BayesLaplace` |
| 5 | GMM | **Non-conjugate** (Gaussian mixture, no closed form) | `BayesLaplace` with a log-likelihood-encoded statistical model — see `-S 5` below |

The conjugate benchmarks have closed-form Normal posteriors after fixed-nuisance reduction, so they validate the end-to-end computation against an analytical answer. GMM is the case where `BayesLaplace` does genuine non-trivial work that closed-form sampling could not reproduce.

## Getting Started

### Cloning the Repository

The correct way to clone this repository to get the submodules is:
```sh
git clone --recursive git@github.com:signaloid/Signaloid-Demo-MachineLearningAndArtificialIntelligence-PosteriorDB.git
```

If you forgot to clone with `--recursive` and end up with empty submodule directories, you can remedy this with:
```sh
git submodule update --init
```

## Running on Signaloid Cloud Developer Platform

To run this application on the [Signaloid Cloud Developer Platform](https://signaloid.io), you need a Signaloid account[^3]. You can sign up using [this link](https://get.signaloid.io).

Once you have an account, click the "add to signaloid.io" button at the top of this README to connect this repository to the platform and run the application.

### Choosing a core

The default core, a C0Pro Rome core at precision 512, gives accurate results for every output. These results were checked against a native Monte Carlo reference.

| Core type | Outputs it supports |
|---|---|
| Rome, Athens (dependency tracking None or Basic) | All, at precision 512. Radon (`-S 4`) needs precision 512: its posterior comes out about 15 percent too wide at precision 256. The other outputs are accurate from precision 256 up. |
| Mercury | None. Mercury cores do not support `UxHwDoubleBayesLaplace`, which every output uses. |
| Europa, Jupiter | Not evaluated. |

## Running locally

You can compile and run this application locally as a native Monte Carlo implementation, using the GNU Scientific Library[^2] (via the `compat` submodule) to generate variates for the importance-sampling proposal. Set the `GSL_RNG_SEED` environment variable to make a native run reproducible.

### Prerequisites

The native build needs GNU Make, a C compiler, and GSL.

On Linux (Debian/Ubuntu):
```bash
sudo apt-get install -y build-essential libgsl-dev
```

On macOS, install the Xcode Command Line Tools and then install GSL with [Homebrew](https://brew.sh):
```bash
xcode-select --install
brew install gsl
```

### Compilation

From the repository root:
```bash
make local-build
```

This builds the native Monte Carlo executable `demo-native-mc` at the repository root, against the UxHw compatibility shim in `submodules/compat`. Run `make clean` to remove the build artifacts.

### Execution

Run in Monte Carlo mode with 10,000 iterations for Eight Schools:
```bash
./demo-native-mc -S 0 -M 10000
```

This runs 10,000 outer Monte Carlo iterations of the Eight Schools benchmark. Each outer iteration runs $S = 100$ inner importance samples and writes one self-normalized-resampled $\theta$ to `data.out`. The result is 10,000 approximate posterior draws.

View the results:
```bash
cat data.out
```

The first line of `data.out` contains the execution time in microseconds (μs), and subsequent lines contain output sample values. Monte Carlo mode needs a single output (`-S 0` to `-S 5`).

> **Note:** Without `-M`, the native build cannot compute the posterior: `UxHwDoubleBayesLaplace` is not available natively, so each output prints one draw from its prior, with a warning. The posterior distribution comes from running on the Signaloid platform. Use Monte Carlo mode (`-M N`) for a representative native result.

## Command-Line Options

| Short | Long | Type | Default | Description |
|-------|------|------|---------|-------------|
| `-o` | `--output` | string | - | Path to output CSV file |
| `-S` | `--select-output` | int | all | Select benchmark (0–5). Omit it, or use 6, to run all benchmarks. |
| `-M` | `--multiple-executions` | int | 1 | Number of outer Monte Carlo iterations. The inner importance-sampling count is fixed at 100, and at 10 for Wells Distance (`src/kernel.c`). |
| `-T` | `--time` | flag | false | Enable timing output |
| `-b` | `--benchmarking` | flag | false | Benchmarking mode (prints mean and time in microseconds) |
| `-j` | `--json` | flag | false | Output results in JSON format |
| `-h` | `--help` | flag | false | Display help message |

**Note**: When running on Signaloid's platform, you don't need to set `-M` greater than 1. The distribution-enabled platform returns the full posterior distribution in a single execution.

## Output Types

Use the `-S` option to choose which benchmark to run.

#### `-S 0`: Eight Schools

Hierarchical Normal model: $y_j \mid \theta_j \sim \mathcal{N}(\theta_j, \sigma_j)$, $\theta_j \mid \mu, \tau \sim \mathcal{N}(\mu, \tau)$. The school-level $\theta_j$ is marginalized analytically to give $y_j \mid \mu, \tau \sim \mathcal{N}(\mu, \sqrt{\tau^2 + \sigma_j^2})$. Reports the posterior mean of $\mu$ under prior $\mathcal{N}(0, 5)$, with $\tau$ fixed at the half-Cauchy(0, 5) median of 5.

#### `-S 1`: Wells Distance

Bernoulli logistic regression on well-switching data: $y_i \sim \text{Bernoulli}(\text{logit}^{-1}(\beta_0 + \beta_1 d_i))$. Reports the posterior of the intercept $\beta_0$ under prior $\mathcal{N}(0, 10)$, with $\beta_1 = 0$. With $k$ switches out of $N = 3020$ households, the likelihood of $\beta_0$ is $\text{logit}^{-1}(\beta_0)^k (1 - \text{logit}^{-1}(\beta_0))^{N-k}$, which is proportional to the density of $\log G_1 - \log G_2$ for independent $G_1 \sim \text{Gamma}(k, 1)$ and $G_2 \sim \text{Gamma}(N - k, 1)$. That likelihood is about 270 times narrower than the prior. Bayes' rule is symmetric in its two factors and $\mathcal{N}(\beta_0; 0, 10) = \mathcal{N}(0; \beta_0, 10)$, so the distribution-enabled path passes the likelihood as the prior argument of `UxHwDoubleBayesLaplace` and the $\mathcal{N}(0, 10)$ prior as its statistical model at `observedData = 0`. The result is the exact posterior.

#### `-S 2`: AR(K)

Autoregressive Gaussian model: $y_i \sim \mathcal{N}(\alpha + \sum_k \beta_k y_{i-k-1}, \sigma)$. Reports the posterior mean of the intercept $\alpha$ under prior $\mathcal{N}(0, 10)$, with $\beta_k = 0$ and $\sigma = 2.5$.

#### `-S 3`: ARMA(1,1)

Mixed autoregressive-moving-average model: $y_i \sim \mathcal{N}(\mu + \phi y_{i-1} + \theta \varepsilon_{i-1}, \sigma)$. Reports the posterior mean of $\mu$ under prior $\mathcal{N}(0, 10)$, with $\phi = \theta = 0$ and $\sigma = 2.5$.

#### `-S 4`: Radon

Hierarchical regression with county random effects: $y_i \sim \mathcal{N}(\alpha_{c(i)} + x_i^\top \beta, \sigma_y)$, $\alpha_c \sim \mathcal{N}(\mu_\alpha, \sigma_\alpha)$. The county effect $\alpha_c$ is marginalized analytically. Reports the posterior mean of $\mu_\alpha$ under prior $\mathcal{N}(0, 10)$, with $\sigma_\alpha = \sigma_y = 1$ and $\beta = 0$.

#### `-S 5`: Gaussian Mixture Model

Two-component mixture: $y_i \sim \tau \mathcal{N}(\mu_1, \sigma_1) + (1-\tau) \mathcal{N}(\mu_2, \sigma_2)$. Reports the posterior mean of $\mu_1$ under prior $\mathcal{N}(0, 2)$, with $\mu_2 = 2$, $\sigma_1 = \sigma_2 = 2$, $\tau = 0.5$.

The likelihood is non-conjugate, so this benchmark exercises `UxHwDoubleBayesLaplace` via the **importance-sampling-via-Bayes shim** documented in the [UxHw Bayes-Laplace API guide](https://docs.signaloid.io/docs/uxhw-api/bayesian-inference/bayes-laplace/): for each candidate $\theta$, the callback computes the joint log-likelihood $\ell(\theta) = \sum_i \log p(y_i \mid \theta)$ over the data and returns $\mathcal{N}(0, \sigma(\theta))$ at `observedData = 0`, `numberOfObservations = 1`, with

$$\sigma(\theta) = \exp\!\big({-(\ell(\theta) - \ell_{\text{ref}})}\big).$$

The constant shift $\ell_{\text{ref}}$ keeps $\sigma$ inside the IEEE 754 range across the prior support and cancels in `BayesLaplace`'s normalization, so the resulting posterior is exactly $\pi(\theta) \exp(\ell(\theta))$. The helper lives in `src/posteriordb-distributions.c` as `posteriorDBLogLikToShimSigma`.

## Data

The data sets and models are from PosteriorDB[^1] and are compiled into the application, one benchmark per `src/posteriordb-*.c` file. Each file names its posterior. PosteriorDB is distributed under the BSD 3-Clause License; see [License](#license).

## Repository structure

```
.
├── README.md                    # This file
├── LICENSE                      # License of this repository
├── Makefile                     # Native Monte Carlo build (make local-build)
├── signaloid.yaml               # Signaloid platform configuration
├── src/
│   ├── main.c                   # Entry point and output handling
│   ├── kernel.c                 # Kernel entry points (UxHw and Monte Carlo)
│   ├── posteriordb-benchmarks.c # Benchmark names and per-output dispatch tables
│   ├── posteriordb-*.c          # One benchmark each: data, UxHw and Monte Carlo kernels
│   ├── posteriordb-distributions.c # Log densities and the Laplace approximation
│   ├── posteriordb-random.c     # Random draws and importance resampling
│   ├── utilities.c              # Command-line parsing
│   └── config.mk                # Source list for the Signaloid build
└── submodules/
    ├── common/                  # Command-line parsing and output routines
    └── compat/                  # UxHw compatibility layer for native builds
```

## References

[^1]: Mans Magnusson, Jakob Torgander, Paul-Christian Bürkner et al. "posteriordb: Testing, Benchmarking, and Developing Bayesian Inference Algorithms." 2024. [GitHub](https://github.com/stan-dev/posteriordb)

[^2]: [GNU Scientific Library](https://www.gnu.org/software/gsl/)

[^3]: [Signaloid Developer Documentation](https://docs.signaloid.io)

[^4]: [UxHw API Reference](https://docs.signaloid.io/docs/uxhw-api/)

## License

See [LICENSE](LICENSE).

The data sets and models in `src/posteriordb-eightSchools.c`, `src/posteriordb-wellsDist.c`, `src/posteriordb-arK.c`, `src/posteriordb-arma11.c`, `src/posteriordb-radon.c` and `src/posteriordb-gmm.c` are from PosteriorDB [^1], Copyright (c) 2011-2024, Stan Developers and their Assignees, which is distributed under the BSD 3-Clause License. Those files carry its notice.
