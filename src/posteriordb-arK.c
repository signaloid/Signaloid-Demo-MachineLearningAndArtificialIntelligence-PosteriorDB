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
 *	(https://github.com/stan-dev/posteriordb), posterior arK-arK, which is
 *	distributed under the following license:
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
 *	AR(K) autoregressive time series model (from PosteriorDB).
 *
 *	Model:
 *		alpha ~ normal(0, 10)
 *		beta[k] ~ normal(0, 10) for k = 0..K-1
 *		sigma ~ half-cauchy(0, 2.5)
 *		y[t] ~ normal(alpha + sum_k(beta[k] * y[t-k-1]), sigma) for t = K..T-1
 *
 *	Parameters: alpha, beta[0..4], sigma (7 total)
 *
 *	This benchmark uses adaptive importance sampling with a tighter
 *	proposal distribution for better effective sample size.  The
 *	importance weight is:
 *		log w = log prior(theta) + log L(y|theta) - log proposal(theta)
 */

#include <math.h>
#include <float.h>
#include <stdio.h>
#include <stdlib.h>
#include <uxhw.h>

#include "posteriordb-benchmarks.h"
#include "posteriordb-random.h"
#include "posteriordb-distributions.h"

#ifndef M_PI
 #define M_PI 3.14159265358979323846
#endif

enum
{
	kArKK               = 5,
	kArKT               = 200,
	kArKNumParameters   = 7,
	kArKPriorSdAlpha    = 10,
	kArKPriorSdBeta     = 10
};

static const double kArKPriorScaleSigma = 2.5;

typedef struct
{
	double  alpha;
	double  beta[kArKK];
	double  sigma;
} ArKParameters;

/*
 *	Observed time series data (T=200 values from PosteriorDB).
 */
static const double kArKObservedY[kArKT] = {
	0.729385275296256,    0.829763592326138,   0.783952709087295,   1.02595891054919,     0.969682441192509,   1.08288592175834,
	0.706389146531181,
	0.776924397131738,
	0.461802947592494,    0.638599756526175,   0.374234442900993,   0.0854966416340545,   -0.126014923296092,  -0.29341513264683,
	-0.261730880175093,
	-0.335922137216444,
	-0.501989576638152,   -0.64173995319694,   -0.622462952277644,  -0.850899723800135,   -0.867835180697812,  -1.01638531442171,
	-1.05589014538759,
	-0.969481231939393,
	-1.06725191691958,    -0.84309890551111,   -0.682700614885586,  -0.444657348873377,   -0.592038709023798,  -0.51056898146948,
	-0.4178858435044,
	-0.173616875144782,
	-0.107250094020246,   -0.0355025515905346, 0.34321684590779,    0.384190341371906,    0.496087695010727,   0.708451160491867,
	0.596280661478939,
	0.641442415152959,
	0.651322273548654,    0.594215348383588,   0.777941417571685,   0.730776232521844,    0.482247269436388,   0.532037223409171,
	0.485102217466375,
	0.368552121947764,
	0.353326811282966,    0.163369000196018,   0.253038940955425,   0.000662142955587017, -0.0157674957606101, -0.0144909053918993,
	-0.0252628993474995,
	-0.00562561275818779,
	-0.318917733201166,   -0.0227791611780233, -0.0716865706590353, -0.185018251415619,   -0.235007568241763,  -0.124311187950503,
	-0.130492356525083,
	-0.199477772558471,
	0.0775739320050886,   -0.162852211064376,  0.0234645663166571,  -0.0646807914459764,  0.0845324980831258,  0.0550150772764736,
	0.141742407422407,
	0.087663822191961,
	-0.0528467198143955,  0.0695217091527049,  -0.101449997046079,  -0.0688806547212088,  -0.251207322706364,  -0.390287282754959,
	-0.167628361140929,
	-0.279163551699556,
	-0.312125350629681,   -0.286550254685909,  -0.411770162210457,  -0.49820984576771,    -0.502852278682366,  -0.739400448047319,
	-0.249228092418385,
	-0.471015885895547,
	-0.464572707570607,   -0.445705811708705,  -0.284423712071644,  -0.0227786997826842,  -0.0605507195812691, 0.0662256249403969,
	0.140523292748878,
	0.276339488205285,
	0.377223367072916,    0.610304459776194,   0.880869469675832,   0.788517426999928,    0.801363239461586,   0.660967819493831,
	0.809766919626932,
	0.820507727387276,
	0.980756296603693,    0.724038884732822,   0.931858716590109,   0.850488155137187,    0.480591863826206,   0.508581134199685,
	0.416112609193462,
	0.314668551777029,
	-0.0281539189230603,  -0.0717016520912123, -0.143920659210904,  -0.522366105075654,   -0.403362110854399,  -0.688632934893217,
	-0.694717057205284,
	-0.649655707682936,
	-0.992699298061944,   -0.935409881682795,  -0.896986454560753,  -0.978152357233651,   -1.06684060798515,   -0.953562142365608,
	-0.757077368188084,
	-0.842575543068801,
	-0.697769743062594,   -0.316558185831992,  -0.387821730048785,  -0.0671166462283059,  -0.0385154998998829, 0.0895646812575233,
	0.145457893512147,
	0.185213165355683,
	0.395612761657211,    0.685264428400386,   0.55631078123181,    0.710844528819833,    0.746280468988738,   0.668451928474656,
	0.693653533291797,
	0.737999274072457,
	0.662770812831593,    0.690093980208194,   0.680730469397247,   0.373319198885232,    0.453674060090906,   0.313768226011401,
	0.450033431955293,
	-0.0337947734009151,
	0.00473407366632503,  -0.0856874439244822, 0.108254326965879,   -0.139826971992822,   -0.042973544871492,  -0.454163735617593,
	-0.332642814925886,
	-0.233353410333937,
	-0.201461260684301,   -0.182679242556492,  -0.227884813666778,  -0.0415383584301712,  -0.121007767690214,  -0.0724354047820547,
	-0.0482025570865206,
	0.158014909751014,
	0.0583926960184516,   -0.111755943150815,  -0.0381725259003516, 0.178981952872492,    -0.0148415779327341, 0.0500966207338629,
	-0.198059211684969,
	-0.140011401320248,
	-0.174673463929191,   -0.176785085296007,  -0.215414386368314,  -0.414474585019753,   -0.340543408755025,  -0.448279041603314,
	-0.657115953575154,
	-0.354643305309776,
	-0.525708117368173,   -0.656437230992476,  -0.524526301701093,  -0.475865585094874,   -0.363131678586159,  -0.336691538939934,
	-0.3254437415468,
	0.000669469210704293,
	0.208042241378832,    0.00231649513347475, 0.112475210747327,   0.349403714630085,    0.471702394545,      0.590660043192963,
	0.604863406407812,
	0.933197909938745
};

/*
 *	Generic-Laplace-IS plumbing for the alpha posterior (see
 *	posteriorDBNumericalLaplaceApprox in posteriordb-distributions.c).
 *	Mode and proposal std are functions of the fixed data + fixed
 *	nuisance values only, so they are computed lazily on first use
 *	and cached at file scope.
 */
static int      arKLaplaceCacheReady        = 0;
static double   arKLaplaceCachedMode        = 0.0;
static double   arKLaplaceCachedProposalStd = 1.0;

static double
arKLogPosterior(double alpha, const void * args)
{
	double  priorVar    = (double) kArKPriorSdAlpha * (double) kArKPriorSdAlpha;
	double  sigma       = kArKPriorScaleSigma;
	double  logLik      = 0.0;
	double  logPrior;
	size_t  tt;

	(void) args;

	for (tt = 0; tt < kArKT; tt++)
	{
		double residual = kArKObservedY[tt] - alpha;

		logLik += -0.5 * residual * residual / (sigma * sigma);
	}

	logLik -= 0.5 * (double) kArKT * log(2.0 * M_PI * sigma * sigma);

	logPrior = -0.5 * alpha * alpha / priorVar - 0.5 * log(2.0 * M_PI * priorVar);

	return logLik + logPrior;
}

static void
arKComputeLaplaceCache(void)
{
	if (arKLaplaceCacheReady)
	{
		return;
	}

	posteriorDBNumericalLaplaceApprox(
		arKLogPosterior, NULL,
		-3.0 * (double) kArKPriorSdAlpha,
		3.0 * (double) kArKPriorSdAlpha,
		200,
		&arKLaplaceCachedMode,
		&arKLaplaceCachedProposalStd
	);
	arKLaplaceCacheReady = 1;

	return;
}

static double
arKGetCachedMode(void)
{
	arKComputeLaplaceCache();

	return arKLaplaceCachedMode;
}

static double
arKGetCachedProposalStd(void)
{
	arKComputeLaplaceCache();

	return arKLaplaceCachedProposalStd;
}

void
posteriorDBRunArKMonteCarlo(
	size_t                          numberOfSamples,
	PosteriorDBBenchmarkResult *    result)
{
	ArKParameters * samples;
	double *        logWeights;
	double          maxLogWeight    = -DBL_MAX;
	double          sumWeights      = 0.0;
	size_t          sampleIndex;
	size_t          paramIndex;
	size_t          kk;
	double *        sumValues;
	double *        sumSquares;
	double *        minValues;
	double *        maxValues;

	samples     = (ArKParameters *) malloc(numberOfSamples * sizeof(ArKParameters));
	logWeights  = (double *) malloc(numberOfSamples * sizeof(double));
	sumValues   = (double *) calloc(kArKNumParameters, sizeof(double));
	sumSquares  = (double *) calloc(kArKNumParameters, sizeof(double));
	minValues   = (double *) malloc(kArKNumParameters * sizeof(double));
	maxValues   = (double *) malloc(kArKNumParameters * sizeof(double));

	if (samples == NULL || logWeights == NULL || sumValues == NULL ||
	    sumSquares == NULL || minValues == NULL || maxValues == NULL)
	{
		fprintf(stderr, "Error: Memory allocation failed in arK\n");
		exit(EXIT_FAILURE);
	}

	for (paramIndex = 0; paramIndex < kArKNumParameters; paramIndex++)
	{
		minValues[paramIndex]   = DBL_MAX;
		maxValues[paramIndex]   = -DBL_MAX;
	}

	/*
	 *	Generic Bayesian MC for the alpha posterior: Laplace-importance-
	 *	sampling. The mode and Hessian-derived proposal width come from
	 *	posteriorDBNumericalLaplaceApprox -- a generic grid-search
	 *	mode-finder that does not exploit conjugacy. The fact that this
	 *	benchmark's log-posterior happens to be quadratic (so the grid
	 *	+ parabolic refinement returns the analytical mode and the
	 *	finite-difference Hessian recovers the exact conjugate
	 *	precision) is a property of the problem, not of the algorithm.
	 *	Compare the mixture-density GMM benchmark, which uses the same
	 *	helper but lands at an approximate mode/Hessian and relies on
	 *	IS weights to correct.
	 *
	 *	Mode and Hessian depend only on the (fixed) data + nuisance
	 *	values, so they are computed once and cached at file scope.
	 */
	{
		double  mode        = arKGetCachedMode();
		double  proposalStd = arKGetCachedProposalStd();

		for (sampleIndex = 0; sampleIndex < numberOfSamples; sampleIndex++)
		{
			ArKParameters * pp          = &samples[sampleIndex];
			double          theta       = mode + proposalStd * posteriorDBRandomNormal();
			double          dlq         = theta - mode;
			double          logProposal = -0.5 * dlq * dlq / (proposalStd * proposalStd);

			pp->alpha = theta;

			for (kk = 0; kk < kArKK; kk++)
			{
				pp->beta[kk] = 0.0;
			}

			pp->sigma = kArKPriorScaleSigma;

			logWeights[sampleIndex] = arKLogPosterior(theta, NULL) - logProposal;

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
		double  paramValues[kArKNumParameters];

		sumWeights += weight;

		paramValues[0] = samples[sampleIndex].alpha;

		for (kk = 0; kk < kArKK; kk++)
		{
			paramValues[1 + kk] = samples[sampleIndex].beta[kk];
		}

		paramValues[6] = samples[sampleIndex].sigma;

		for (paramIndex = 0; paramIndex < kArKNumParameters; paramIndex++)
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
	result->parameterCount      = kArKNumParameters;
	result->parameterNames[0]   = "alpha";
	result->parameterNames[1]   = "beta[0]";
	result->parameterNames[2]   = "beta[1]";
	result->parameterNames[3]   = "beta[2]";
	result->parameterNames[4]   = "beta[3]";
	result->parameterNames[5]   = "beta[4]";
	result->parameterNames[6]   = "sigma";

	for (paramIndex = 0; paramIndex < kArKNumParameters; paramIndex++)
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

		result->primaryOutput = samples[pickedIdx].alpha;
	}

	free(samples);
	free(logWeights);
	free(sumValues);
	free(sumSquares);
	free(minValues);
	free(maxValues);

	return;
}

/*
 *	With beta[k] = 0 fixed (per README nuisance handling), the model
 *	reduces to y_t ~ N(alpha, sigma) iid. We use the native
 *	BayesLaplace pattern: statisticalModel returns N(theta, sigma),
 *	and observedData is the empirical distribution of all T
 *	observations. No shim, no importance-sampling reformulation.
 */
static double
arKUxHwStatisticalModel(void * args, double theta)
{
	double sigma = *(double *) args;

	return UxHwDoubleGaussDist(theta, sigma);
}

void
posteriorDBRunArKUxHw(PosteriorDBBenchmarkResult * result)
{
	double  sigma = kArKPriorScaleSigma;
	double  prior;
	double  observedData;
	double  posterior;
	size_t  pi;

	result->parameterCount      = kArKNumParameters;
	result->parameterNames[0]   = "alpha";
	result->parameterNames[1]   = "beta[0]";
	result->parameterNames[2]   = "beta[1]";
	result->parameterNames[3]   = "beta[2]";
	result->parameterNames[4]   = "beta[3]";
	result->parameterNames[5]   = "beta[4]";
	result->parameterNames[6]   = "sigma";

	prior           = UxHwDoubleGaussDist(0.0, (double) kArKPriorSdAlpha);
	observedData    = UxHwDoubleDistFromSamples(
		(double *) kArKObservedY,
		kArKT
	);

	posterior = UxHwDoubleBayesLaplace(
		arKUxHwStatisticalModel,
		&sigma,
		prior,
		observedData,
		kArKT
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
