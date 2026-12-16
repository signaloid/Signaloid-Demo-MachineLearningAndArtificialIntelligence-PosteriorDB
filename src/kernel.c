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

#include <stddef.h>
#include <stdbool.h>
#include "kernel.h"

_Static_assert(
	(int) kOutputVariableIndexMax == (int) kPosteriorDBBenchmarkIndexMax,
	"Output variable indices must match benchmark indices"
);

/*
 *	Inner importance-sampling count per benchmark invocation. In Monte Carlo mode,
 *	`-M N` controls the outer loop in `calculateOutputMonteCarlo()` (independent
 *	estimator samples), while this constant controls how many IS samples each
 *	estimator run uses internally.
 *	Decoupling the two keeps the cost linear in N for large N.
 *
 *	For Laplace-IS with a proposal close to the posterior, ESS approaches N_inner,
 *	so 100 inner samples give ~100 effectively-iid posterior draws -- more than
 *	enough quality for the multinomial-resample-one step that emits one posterior
 *	sample per outer iteration.
 *
 *	Wells gets a smaller inner-S because its Bernoulli-logit log-likelihood is
 *	asymptotically Gaussian with N=3020 observations, so the Laplace-IS proposal
 *	is nearly exact and ESS saturates with very few samples. Cutting S from 100
 *	to 10 reduces Wells's MC wall time ~10x without measurable quality loss.
 */
enum
{
	kPosteriorDBConstantInnerImportanceSamplesDefault   = 100,
	kPosteriorDBConstantInnerImportanceSamplesWells     = 10,
};

static size_t
posteriorDBInnerImportanceSamplesFor(size_t benchmarkIndex)
{
	if (benchmarkIndex == (size_t) kPosteriorDBBenchmarkIndexWellsDist)
	{
		return (size_t) kPosteriorDBConstantInnerImportanceSamplesWells;
	}

	return (size_t) kPosteriorDBConstantInnerImportanceSamplesDefault;
}

void
calculateOutputUxHw(
	size_t      outputSelect,
	double *    outputVariables)
{
	PosteriorDBBenchmarkResult  result              = { 0 };
	bool                        calculateAllOutputs = (outputSelect == kOutputVariableIndexMax);
	size_t                      benchmarkIndex;

	for (benchmarkIndex = 0; benchmarkIndex < (size_t) kOutputVariableIndexMax; benchmarkIndex++)
	{
		if (calculateAllOutputs || (outputSelect == benchmarkIndex))
		{
			runPosteriorDBBenchmarkUxHw(benchmarkIndex, &result);

			outputVariables[benchmarkIndex] = result.primaryOutput;
		}
	}

	return;
}

void
calculateOutputMonteCarlo(
	size_t      outputSelect,
	size_t      numberOfMonteCarloIterations,
	double *    outputVariables,
	double *    monteCarloOutputSamples)
{
	PosteriorDBBenchmarkResult  result          = { 0 };
	size_t                      numberOfSamples = posteriorDBInnerImportanceSamplesFor(outputSelect);

	/*
	 *	Each iteration is an independent importance-sampling run, whose primary
	 *	output is one posterior sample (multinomial resample of the weighted
	 *	inner samples).
	 */
	for (size_t ii = 0; ii < numberOfMonteCarloIterations; ii++)
	{
		runPosteriorDBBenchmarkMonteCarlo(outputSelect, numberOfSamples, &result);

		monteCarloOutputSamples[ii]     = result.primaryOutput;
		outputVariables[outputSelect]   = result.primaryOutput;
	}

	return;
}
