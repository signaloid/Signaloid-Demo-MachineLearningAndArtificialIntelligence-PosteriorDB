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

#include <stdio.h>
#include <stdlib.h>
#include "posteriordb-benchmarks.h"

typedef void (* PosteriorDBBenchmarkUxHwFunction)(PosteriorDBBenchmarkResult * result);
typedef void (* PosteriorDBBenchmarkMonteCarloFunction)(size_t numberOfSamples, PosteriorDBBenchmarkResult * result);

static const PosteriorDBBenchmarkUxHwFunction kPosteriorDBBenchmarkUxHwFunctions[kPosteriorDBBenchmarkIndexMax] = {
	[kPosteriorDBBenchmarkIndexEightSchools]    = posteriorDBRunEightSchoolsUxHw,
	[kPosteriorDBBenchmarkIndexWellsDist]       = posteriorDBRunWellsDistUxHw,
	[kPosteriorDBBenchmarkIndexArK]             = posteriorDBRunArKUxHw,
	[kPosteriorDBBenchmarkIndexArma11]          = posteriorDBRunArma11UxHw,
	[kPosteriorDBBenchmarkIndexRadon]           = posteriorDBRunRadonUxHw,
	[kPosteriorDBBenchmarkIndexGmm]             = posteriorDBRunGmmUxHw,
};

static const PosteriorDBBenchmarkMonteCarloFunction kPosteriorDBBenchmarkMonteCarloFunctions[kPosteriorDBBenchmarkIndexMax] = {
	[kPosteriorDBBenchmarkIndexEightSchools]    = posteriorDBRunEightSchoolsMonteCarlo,
	[kPosteriorDBBenchmarkIndexWellsDist]       = posteriorDBRunWellsDistMonteCarlo,
	[kPosteriorDBBenchmarkIndexArK]             = posteriorDBRunArKMonteCarlo,
	[kPosteriorDBBenchmarkIndexArma11]          = posteriorDBRunArma11MonteCarlo,
	[kPosteriorDBBenchmarkIndexRadon]           = posteriorDBRunRadonMonteCarlo,
	[kPosteriorDBBenchmarkIndexGmm]             = posteriorDBRunGmmMonteCarlo,
};

static const char * kPosteriorDBBenchmarkNames[kPosteriorDBBenchmarkIndexMax] = {
	"Eight Schools",
	"Wells Distance",
	"AR(K)",
	"ARMA(1,1)",
	"Radon",
	"GMM",
};

const char *
getPosteriorDBBenchmarkName(size_t benchmarkIndex)
{
	if (benchmarkIndex >= kPosteriorDBBenchmarkIndexMax)
	{
		return "Unknown";
	}

	return kPosteriorDBBenchmarkNames[benchmarkIndex];
}

/**
 *	@brief	Print an "unknown benchmark index" diagnostic and exit.
 *
 *	@param	benchmarkIndex	: The out-of-range benchmark index.
 */
static void
posteriorDBUnknownBenchmarkIndex(size_t benchmarkIndex)
{
	fprintf(stderr, "Error: Unknown benchmark index %zu\n", benchmarkIndex);
	exit(EXIT_FAILURE);
}

void
runPosteriorDBBenchmarkUxHw(
	size_t                          benchmarkIndex,
	PosteriorDBBenchmarkResult *    result)
{
	if (benchmarkIndex >= kPosteriorDBBenchmarkIndexMax)
	{
		posteriorDBUnknownBenchmarkIndex(benchmarkIndex);
	}

	kPosteriorDBBenchmarkUxHwFunctions[benchmarkIndex](result);

	return;
}

void
runPosteriorDBBenchmarkMonteCarlo(
	size_t                          benchmarkIndex,
	size_t                          numberOfSamples,
	PosteriorDBBenchmarkResult *    result)
{
	if (benchmarkIndex >= kPosteriorDBBenchmarkIndexMax)
	{
		posteriorDBUnknownBenchmarkIndex(benchmarkIndex);
	}

	kPosteriorDBBenchmarkMonteCarloFunctions[benchmarkIndex](numberOfSamples, result);

	return;
}
