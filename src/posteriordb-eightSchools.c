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
 *
 *	The data set and model in this file are from PosteriorDB
 *	(https://github.com/stan-dev/posteriordb), posterior
 *	eight_schools-eight_schools_centered, which is distributed under the
 *	following license:
 *
 *	Copyright (c) 2011-2024, Stan Developers and their Assignees
 *	All rights reserved.
 *
 *	Redistribution and use in source and binary forms, with or without
 *	modification, are permitted provided that the following conditions are
 *	met:
 *
 *	- Redistributions of source code must retain the above copyright
 *	notice, this list of conditions and the following disclaimer.
 *
 *	- Redistributions in binary form must reproduce the above copyright
 *	notice, this list of conditions and the following disclaimer in the
 *	documentation and/or other materials provided with the distribution.
 *
 *	- Neither the name of the copyright holder nor the names of its
 *	contributors may be used to endorse or promote products derived from
 *	this software without specific prior written permission.
 *
 *	THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
 *	"AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
 *	LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR
 *	A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT
 *	HOLDER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL,
 *	SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT
 *	LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE,
 *	DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY
 *	THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
 *	(INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
 *	OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 */

/*
 *	Eight Schools hierarchical Bayesian model.
 *
 *	Model:
 *		mu ~ normal(0, 5)
 *		tau ~ half-cauchy(0, 5)
 *		theta[j] ~ normal(mu, tau)
 *		y[j] ~ normal(theta[j], sigma[j])
 *
 *	Parameters: mu, tau, theta[0..7] (10 total)
 *
 *	Reference posterior means (Stan/PosteriorDB):
 *		E[mu|y]    ~ 4.41
 *		E[tau|y]   ~ 3.60
 *		E[theta|y] ~ [6.15, 4.94, 3.91, 4.80, 3.61, 4.05, 6.32, 4.88]
 */

#include <math.h>
#include <float.h>
#include <stdio.h>
#include <stdlib.h>
#include <uxhw.h>

#include "posteriordb-benchmarks.h"
#include "posteriordb-random.h"
#include "posteriordb-distributions.h"

enum
{
	kEightSchoolsNumSchools     = 8,
	kEightSchoolsNumParameters  = 10,
	kEightSchoolsPriorSdMu      = 5,
	kEightSchoolsPriorScaleTau  = 5
};

typedef struct
{
	double  mu;
	double  tau;
	double  theta[kEightSchoolsNumSchools];
} EightSchoolsParameters;

static const double kEightSchoolsObservedEffects[kEightSchoolsNumSchools] = {
	28.0, 8.0, -3.0, 7.0, -1.0, 1.0, 18.0, 12.0
};

static const double kEightSchoolsStandardErrors[kEightSchoolsNumSchools] = {
	15.0, 10.0, 16.0, 11.0, 9.0, 11.0, 10.0, 18.0
};

/*
 *	Generic-Laplace-IS plumbing for the mu posterior. Mode and proposal
 *	std are functions of the fixed data + nuisance values only, so
 *	cached at file scope.
 */
static int      eightSchoolsLaplaceCacheReady           = 0;
static double   eightSchoolsLaplaceCachedMode           = 0.0;
static double   eightSchoolsLaplaceCachedProposalStd    = 1.0;

static double
eightSchoolsLogPosterior(double mu, const void * args)
{
	double  tau         = (double) kEightSchoolsPriorScaleTau;
	double  priorVar    = (double) kEightSchoolsPriorSdMu * (double) kEightSchoolsPriorSdMu;
	double  logLik      = 0.0;
	double  logPrior;
	size_t  jj;

	(void) args;

	/*
	 *	After marginalizing theta_j with tau fixed, each y_j is
	 *	N(mu, sqrt(tau^2 + sigma_j^2)) independently.
	 */
	for (jj = 0; jj < kEightSchoolsNumSchools; jj++)
	{
		double  sigmaJ      = kEightSchoolsStandardErrors[jj];
		double  s2          = tau * tau + sigmaJ * sigmaJ;
		double  residual    = kEightSchoolsObservedEffects[jj] - mu;

		logLik += -0.5 * residual * residual / s2 - 0.5 * log(2.0 * M_PI * s2);
	}

	logPrior = -0.5 * mu * mu / priorVar - 0.5 * log(2.0 * M_PI * priorVar);

	return logLik + logPrior;
}

static void
eightSchoolsComputeLaplaceCache(void)
{
	if (eightSchoolsLaplaceCacheReady)
	{
		return;
	}

	posteriorDBNumericalLaplaceApprox(
		eightSchoolsLogPosterior, NULL,
		-3.0 * (double) kEightSchoolsPriorSdMu,
		3.0 * (double) kEightSchoolsPriorSdMu,
		200,
		&eightSchoolsLaplaceCachedMode,
		&eightSchoolsLaplaceCachedProposalStd
	);
	eightSchoolsLaplaceCacheReady = 1;

	return;
}

static double
eightSchoolsGetCachedMode(void)
{
	eightSchoolsComputeLaplaceCache();

	return eightSchoolsLaplaceCachedMode;
}

static double
eightSchoolsGetCachedProposalStd(void)
{
	eightSchoolsComputeLaplaceCache();

	return eightSchoolsLaplaceCachedProposalStd;
}

void
posteriorDBRunEightSchoolsMonteCarlo(
	size_t                          numberOfSamples,
	PosteriorDBBenchmarkResult *    result)
{
	EightSchoolsParameters *    samples;
	double *                    logWeights;
	double                      maxLogWeight    = -DBL_MAX;
	double                      sumWeights      = 0.0;
	size_t                      sampleIndex;
	size_t                      schoolIndex;
	size_t                      paramIndex;
	double *                    sumValues;
	double *                    sumSquares;
	double *                    minValues;
	double *                    maxValues;

	samples     = (EightSchoolsParameters *) malloc(numberOfSamples * sizeof(EightSchoolsParameters));
	logWeights  = (double *) malloc(numberOfSamples * sizeof(double));
	sumValues   = (double *) calloc(kEightSchoolsNumParameters, sizeof(double));
	sumSquares  = (double *) calloc(kEightSchoolsNumParameters, sizeof(double));
	minValues   = (double *) malloc(kEightSchoolsNumParameters * sizeof(double));
	maxValues   = (double *) malloc(kEightSchoolsNumParameters * sizeof(double));

	if (samples == NULL || logWeights == NULL || sumValues == NULL ||
	    sumSquares == NULL || minValues == NULL || maxValues == NULL)
	{
		fprintf(stderr, "Error: Memory allocation failed in eightSchools\n");
		exit(EXIT_FAILURE);
	}

	for (paramIndex = 0; paramIndex < kEightSchoolsNumParameters; paramIndex++)
	{
		minValues[paramIndex]   = DBL_MAX;
		maxValues[paramIndex]   = -DBL_MAX;
	}

	/*
	 *	Generic Bayesian MC: Laplace-IS via posteriorDBNumerical-
	 *	LaplaceApprox. With tau fixed (per README nuisance handling)
	 *	and theta_j marginalized analytically inside the per-school
	 *	likelihood term y_j | mu, tau ~ N(mu, sqrt(tau^2 + sigma_j^2)),
	 *	the log-posterior is heteroscedastic-Gaussian in mu but still
	 *	quadratic, so the generic mode-finder converges to the
	 *	conjugate posterior mean / Hessian. Mode and proposal std are
	 *	cached at file scope.
	 */
	{
		double  mode        = eightSchoolsGetCachedMode();
		double  proposalStd = eightSchoolsGetCachedProposalStd();
		double  tau         = (double) kEightSchoolsPriorScaleTau;

		for (sampleIndex = 0; sampleIndex < numberOfSamples; sampleIndex++)
		{
			EightSchoolsParameters *    pp          = &samples[sampleIndex];
			double                      theta       = mode + proposalStd * posteriorDBRandomNormal();
			double                      dlq         = theta - mode;
			double                      logProposal = -0.5 * dlq * dlq / (proposalStd * proposalStd);

			pp->mu  = theta;
			pp->tau = tau;

			for (schoolIndex = 0; schoolIndex < kEightSchoolsNumSchools; schoolIndex++)
			{
				pp->theta[schoolIndex] = theta;
			}

			logWeights[sampleIndex] = eightSchoolsLogPosterior(theta, NULL) - logProposal;

			if (logWeights[sampleIndex] > maxLogWeight)
			{
				maxLogWeight = logWeights[sampleIndex];
			}
		}
	}

	/*
	 *	Pass 2: Compute weighted statistics.
	 */
	for (sampleIndex = 0; sampleIndex < numberOfSamples; sampleIndex++)
	{
		double  weight = exp(logWeights[sampleIndex] - maxLogWeight);
		double  paramValues[kEightSchoolsNumParameters];

		sumWeights += weight;

		paramValues[0]  = samples[sampleIndex].mu;
		paramValues[1]  = samples[sampleIndex].tau;

		for (schoolIndex = 0; schoolIndex < kEightSchoolsNumSchools; schoolIndex++)
		{
			paramValues[2 + schoolIndex] = samples[sampleIndex].theta[schoolIndex];
		}

		for (paramIndex = 0; paramIndex < kEightSchoolsNumParameters; paramIndex++)
		{
			sumValues[paramIndex]   += weight * paramValues[paramIndex];
			sumSquares[paramIndex]  += weight * paramValues[paramIndex] * paramValues[paramIndex];

			if (paramValues[paramIndex] < minValues[paramIndex])
			{
				minValues[paramIndex] = paramValues[paramIndex];
			}

			if (paramValues[paramIndex] > maxValues[paramIndex])
			{
				maxValues[paramIndex] = paramValues[paramIndex];
			}
		}
	}

	/*
	 *	Normalize and populate result.
	 */
	result->parameterCount      = kEightSchoolsNumParameters;
	result->parameterNames[0]   = "mu";
	result->parameterNames[1]   = "tau";
	result->parameterNames[2]   = "theta[0]";
	result->parameterNames[3]   = "theta[1]";
	result->parameterNames[4]   = "theta[2]";
	result->parameterNames[5]   = "theta[3]";
	result->parameterNames[6]   = "theta[4]";
	result->parameterNames[7]   = "theta[5]";
	result->parameterNames[8]   = "theta[6]";
	result->parameterNames[9]   = "theta[7]";

	for (paramIndex = 0; paramIndex < kEightSchoolsNumParameters; paramIndex++)
	{
		result->means[paramIndex]       = sumValues[paramIndex] / sumWeights;
		result->variances[paramIndex]   = (sumSquares[paramIndex] / sumWeights)
		                                  - (result->means[paramIndex] * result->means[paramIndex]);
		result->mins[paramIndex]    = minValues[paramIndex];
		result->maxes[paramIndex]   = maxValues[paramIndex];
	}

	{
		size_t pickedIdx = posteriorDBResampleIndex(
			logWeights, maxLogWeight, numberOfSamples
		);

		result->primaryOutput = samples[pickedIdx].mu;
	}

	free(samples);
	free(logWeights);
	free(sumValues);
	free(sumSquares);
	free(minValues);
	free(maxValues);

	return;
}

#ifndef M_PI
 #define M_PI 3.14159265358979323846
#endif

/*
 *	With tau fixed and theta_j marginalized analytically, each
 *	y_j ~ N(mu, s_j) independently, where s_j^2 = tau^2 + sigma_j^2.
 *	The BLUE estimator
 *	  muHat = sum(y_j / s_j^2) / sum(1/s_j^2)
 *	is sufficient for mu under this model and has sampling
 *	distribution muHat ~ N(mu, sBlue) with
 *	  sBlue^2 = 1 / sum(1/s_j^2).
 *	We feed muHat as a single point-mass observation to BayesLaplace
 *	with statisticalModel = N(theta, sBlue). No shim, no per-school
 *	loop inside the callback — closed-form Bayesian conjugate.
 */
static double
eightSchoolsUxHwStatisticalModel(void * args, double theta)
{
	double sBlue = *(double *) args;

	return UxHwDoubleGaussDist(theta, sBlue);
}

void
posteriorDBRunEightSchoolsUxHw(PosteriorDBBenchmarkResult * result)
{
	double  tau         = (double) kEightSchoolsPriorScaleTau;
	double  weightSum   = 0.0;
	double  weightedY   = 0.0;
	double  muHat;
	double  sBlue;
	double  prior;
	double  posterior;
	size_t  jj;
	size_t  pi;

	result->parameterCount      = kEightSchoolsNumParameters;
	result->parameterNames[0]   = "mu";
	result->parameterNames[1]   = "tau";
	result->parameterNames[2]   = "theta[0]";
	result->parameterNames[3]   = "theta[1]";
	result->parameterNames[4]   = "theta[2]";
	result->parameterNames[5]   = "theta[3]";
	result->parameterNames[6]   = "theta[4]";
	result->parameterNames[7]   = "theta[5]";
	result->parameterNames[8]   = "theta[6]";
	result->parameterNames[9]   = "theta[7]";

	for (jj = 0; jj < kEightSchoolsNumSchools; jj++)
	{
		double  sigmaJ  = kEightSchoolsStandardErrors[jj];
		double  s2      = tau * tau + sigmaJ * sigmaJ;
		double  w       = 1.0 / s2;

		weightSum   += w;
		weightedY   += w * kEightSchoolsObservedEffects[jj];
	}

	muHat   = weightedY / weightSum;
	sBlue   = sqrt(1.0 / weightSum);

	prior = UxHwDoubleGaussDist(0.0, (double) kEightSchoolsPriorSdMu);

	posterior = UxHwDoubleBayesLaplace(
		eightSchoolsUxHwStatisticalModel,
		&sBlue,
		prior,
		muHat,
		1
	);

	result->primaryOutput   = posterior;
	result->means[0]        = UxHwDoubleNthMoment(posterior, 1);
	result->variances[0]    = UxHwDoubleNthMoment(posterior, 2);
	result->mins[0]         = UxHwDoubleSupportMin(posterior);
	result->maxes[0]        = UxHwDoubleSupportMax(posterior);

	for (pi = 1; pi < result->parameterCount; pi++)
	{
		result->means[pi]       = 0.0;
		result->variances[pi]   = 0.0;
		result->mins[pi]        = 0.0;
		result->maxes[pi]       = 0.0;
	}

	return;
}
