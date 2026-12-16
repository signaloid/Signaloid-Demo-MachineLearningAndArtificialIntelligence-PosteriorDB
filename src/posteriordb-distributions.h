/*
 *	Copyright (c) 2026, Signaloid.
 *
 *	Permission is hereby granted, free of charge, to any person obtaining a copy
 *	of this software and associated documentation files (the "Software"), to deal
 *	in the Software without restriction, including without limitation the rights
 *	to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 *	copies of the Software, and to permit persons to whom the Software is
 *	furnished to do so, subject to the following conditions:
 *
 *	The above copyright notice and this permission notice shall be included in all
 *	copies or substantial portions of the Software.
 *
 *	THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 *	IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 *	FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 *	AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 *	LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 *	OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 *	SOFTWARE.
 */

#pragma once

/**
 *	@brief	Log-density of the normal distribution (full form).
 */
double
posteriorDBLogNormalPdf(double x, double mu, double sigma);

/**
 *	@brief	Log-probability of Bernoulli with logit parameterization.
 */
double
posteriorDBLogBernoulliLogitPmf(int y, double eta);

/**
 *	@brief	Log-sum-exp of two values.
 */
double
posteriorDBLogSumExp(double a, double b);

/**
 *	@brief	Log of mixture density.
 */
double
posteriorDBLogMix(double theta, double logP1, double logP2);

/**
 *	@brief	Log of the gamma function using Lanczos approximation.
 */
double
posteriorDBLogGammaFn(double x);

/**
 *	@brief	Callback signature for the generic Laplace-approximation helper.
 *		Returns the unnormalized log-posterior (log-prior + log-likelihood,
 *		up to any constant) at the candidate theta.
 *
 *	@param	theta	The candidate parameter value.
 *	@param	args	Caller-supplied opaque pointer (typically a struct
 *			carrying prior parameters and fixed nuisance values).
 *	@return	Unnormalized log-posterior at theta.
 */
typedef double (* PosteriorDBLogPosteriorFn)(double theta, const void * args);

/**
 *	@brief	Generic Laplace approximation: locate the posterior mode and
 *		compute a Gaussian-proposal width by grid search + finite-
 *		difference Hessian.
 *
 *		This is the generic Bayesian inference primitive used as the
 *		IS proposal for every active benchmark's MC path. It does not
 *		exploit conjugacy, sufficient statistics, or any benchmark-
 *		specific structure -- it only sees the log-posterior callback.
 *		For benchmarks whose log-posterior is exactly quadratic
 *		(Normal-prior + Normal-iid-likelihood), the grid + parabolic
 *		refinement converges to the analytical mode, and the finite-
 *		difference Hessian recovers the exact conjugate posterior
 *		precision; that's the "Brownian motion under Euler-Maruyama"
 *		case. For non-conjugate benchmarks (GMM), the same procedure
 *		produces the standard Laplace approximation, which Laplace-IS
 *		then uses as the proposal and corrects via importance weights.
 *
 *	@param	logPost		Caller-supplied unnormalized-log-posterior callback.
 *	@param	args		Opaque pointer passed through to logPost.
 *	@param	gridLow, gridHigh
 *				Search interval for the mode (typically prior 3-sigma).
 *	@param	gridPoints	Number of evaluations across [gridLow, gridHigh].
 *	@param	outMode		Out: parabolically-refined mode estimate.
 *	@param	outProposalStd	Out: sqrt(-1/Hessian) at the mode, or a
 *				sensible fallback if Hessian is non-negative.
 */
void
posteriorDBNumericalLaplaceApprox(
	PosteriorDBLogPosteriorFn   logPost,
	const void *                args,
	double                      gridLow,
	double                      gridHigh,
	size_t                      gridPoints,
	double *                    outMode,
	double *                    outProposalStd);

/**
 *	@brief	Map a log-likelihood scalar to a Gaussian sigma for the
 *		documented importance-sampling-via-Bayes pattern, using
 *		log-likelihood shifting (no /N hack).
 *
 *		For a benchmark whose posterior cannot be expressed as a
 *		closed-form Gaussian (so the conjugate Laplace-IS doesn't
 *		apply), the UxHw path uses BayesLaplace's documented IS
 *		pattern: statisticalModel returns N(0, sigma(theta)) and is
 *		called at observedData=0 with numberOfObservations=1. The
 *		Gaussian density at 0 is 1/(sqrt(2pi)*sigma), so choosing
 *		sigma(theta) = exp(-(logLik(theta) - logLikRef)) makes the
 *		density proportional to exp(logLik(theta)) -- the textbook
 *		Bayesian likelihood. The constant logLikRef cancels in
 *		BayesLaplace's normalization. Choose it close to the maximum
 *		log-likelihood across the prior support to keep sigma in IEEE
 *		754 range; see each non-conjugate benchmark's UxHw path for
 *		how it precomputes a reference logLikRef before the
 *		BayesLaplace call.
 *
 *	@param	logLik		The log-likelihood at the candidate theta.
 *	@param	logLikRef	A reference log-likelihood (usually evaluated
 *				at the posterior mode or a Laplace approximation
 *				center).
 *	@return	sigma to pass to UxHwDoubleGaussDist(0, sigma).
 */
double
posteriorDBLogLikToShimSigma(double logLik, double logLikRef);
