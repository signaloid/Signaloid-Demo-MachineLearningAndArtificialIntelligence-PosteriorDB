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

#include <math.h>
#include <float.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>

#include "posteriordb-distributions.h"

#ifndef M_PI
 #define M_PI 3.14159265358979323846
#endif

#ifndef M_LN2
 #define M_LN2 0.693147180559945309417
#endif

enum
{
	kPosteriorDBDistributionsLanczosNumCoeffs = 6
};

static const double kPosteriorDBDistributionsLog2Pi = 1.8378770664093454836;

static const double kPosteriorDBDistributionsLanczosCoeff[] = {
	76.18009172947146,
	-86.50532032941677,
	24.01409824083091,
	-1.231739572450155,
	0.1208650973866179e-2,
	-0.5395239384953e-5
};

double
posteriorDBLogGammaFn(double x)
{
	double  yy  = x;
	double  tmp = x + 5.5;
	double  ser = 1.000000000190015;
	size_t  coeffIndex;

	tmp -= (x + 0.5) * log(tmp);

	for (coeffIndex = 0; coeffIndex < kPosteriorDBDistributionsLanczosNumCoeffs; coeffIndex++)
	{
		yy  += 1.0;
		ser += kPosteriorDBDistributionsLanczosCoeff[coeffIndex] / yy;
	}

	return -tmp + log(2.5066282746310005 * ser / x);
}

double
posteriorDBLogNormalPdf(double x, double mu, double sigma)
{
	double zz = (x - mu) / sigma;

	return -0.5 * zz * zz - log(sigma) - 0.5 * kPosteriorDBDistributionsLog2Pi;
}

double
posteriorDBLogBernoulliLogitPmf(int y, double eta)
{
	double log1pexp;

	if (eta > 20.0)
	{
		log1pexp = eta;
	}
	else if (eta < -20.0)
	{
		log1pexp = exp(eta);
	}
	else if (eta > 0.0)
	{
		log1pexp = eta + log(1.0 + exp(-eta));
	}
	else
	{
		log1pexp = log(1.0 + exp(eta));
	}

	if (y == 1)
	{
		return eta - log1pexp;
	}
	else
	{
		return -log1pexp;
	}
}

double
posteriorDBLogSumExp(double a, double b)
{
	double  maxVal;
	double  minVal;

	if (a == -INFINITY)
	{
		return b;
	}

	if (b == -INFINITY)
	{
		return a;
	}

	maxVal  = (a > b) ? a : b;
	minVal  = (a > b) ? b : a;

	return maxVal + log(1.0 + exp(minVal - maxVal));
}

double
posteriorDBLogMix(double theta, double logP1, double logP2)
{
	double  logTerm1;
	double  logTerm2;

	logTerm1    = log(theta) + logP1;
	logTerm2    = log(1.0 - theta) + logP2;

	return posteriorDBLogSumExp(logTerm1, logTerm2);
}

void
posteriorDBNumericalLaplaceApprox(
	PosteriorDBLogPosteriorFn   logPost,
	const void *                args,
	double                      gridLow,
	double                      gridHigh,
	size_t                      gridPoints,
	double *                    outMode,
	double *                    outProposalStd)
{
	double *    gridLP;
	double      gridSpacing;
	double      bestLP  = -DBL_MAX;
	size_t      bestIdx = 0;
	size_t      ii;
	double      mode;
	double      hessianStep;
	double      lpC;
	double      lpP;
	double      lpM;
	double      hess;

	if (gridPoints < 3)
	{
		gridPoints = 3;
	}
	gridSpacing = (gridHigh - gridLow) / (double) (gridPoints - 1);

	gridLP = (double *) malloc(gridPoints * sizeof(double));

	if (gridLP == NULL)
	{
		fprintf(
			stderr,
			"Error: Memory allocation failed in posteriorDBNumericalLaplaceApprox\n"
		);
		exit(EXIT_FAILURE);
	}

	for (ii = 0; ii < gridPoints; ii++)
	{
		double theta = gridLow + (double) ii * gridSpacing;

		gridLP[ii] = logPost(theta, args);

		if (gridLP[ii] > bestLP)
		{
			bestLP  = gridLP[ii];
			bestIdx = ii;
		}
	}

	/*
	 *	Parabolic-vertex refinement of the grid maximum. For a
	 *	quadratic log-posterior (any Normal-prior + Normal-iid-
	 *	likelihood case) this returns the exact analytical mode.
	 */
	if (bestIdx > 0 && bestIdx + 1 < gridPoints)
	{
		double  l       = gridLP[bestIdx - 1];
		double  c       = gridLP[bestIdx];
		double  r       = gridLP[bestIdx + 1];
		double  denom   = l - 2.0 * c + r;

		if (denom != 0.0)
		{
			double offset = 0.5 * (l - r) / denom;

			mode = gridLow + ((double) bestIdx + offset) * gridSpacing;
		}
		else
		{
			mode = gridLow + (double) bestIdx * gridSpacing;
		}
	}
	else
	{
		mode = gridLow + (double) bestIdx * gridSpacing;
	}

	free(gridLP);

	/*
	 *	Finite-difference Hessian at the (refined) mode. Step size is
	 *	a fraction of grid spacing -- small enough to capture the
	 *	local curvature, large enough that double-precision noise in
	 *	the log-posterior evaluation does not dominate the second
	 *	difference.
	 */
	hessianStep = 0.1 * gridSpacing;
	lpC         = logPost(mode, args);
	lpP         = logPost(mode + hessianStep, args);
	lpM         = logPost(mode - hessianStep, args);
	hess        = (lpP - 2.0 * lpC + lpM) / (hessianStep * hessianStep);

	if (hess >= 0.0 || !isfinite(hess))
	{
		/*
		 *	Degenerate case: fall back to a wide Gaussian over the
		 *	grid range so IS can at least proceed.
		 */
		*outProposalStd = (gridHigh - gridLow) / 6.0;
	}
	else
	{
		*outProposalStd = sqrt(-1.0 / hess);
	}
	*outMode = mode;

	return;
}

double
posteriorDBLogLikToShimSigma(double logLik, double logLikRef)
{
	double delta = logLik - logLikRef;

	/*
	 *	Clamp delta so exp(-delta) stays in IEEE 754 range. If the
	 *	candidate theta has likelihood far below the reference,
	 *	exp(-delta) overflows to inf, which is fine functionally
	 *	(infinite sigma => zero density => zero posterior contribution
	 *	at that theta), but we cap it at a representable value to keep
	 *	BayesLaplace's internal arithmetic well-defined.
	 */
	if (delta > 700.0)
	{
		delta = 700.0;
	}

	if (delta < -700.0)
	{
		delta = -700.0;
	}

	return exp(-delta);
}
