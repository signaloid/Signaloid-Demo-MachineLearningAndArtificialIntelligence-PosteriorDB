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

#include <stdlib.h>
#include <stdbool.h>

enum
{
	kPosteriorDBBenchmarkMaxParameters = 16
};

typedef enum
{
	kPosteriorDBBenchmarkIndexEightSchools = 0,
	kPosteriorDBBenchmarkIndexWellsDist,
	kPosteriorDBBenchmarkIndexArK,
	kPosteriorDBBenchmarkIndexArma11,
	kPosteriorDBBenchmarkIndexRadon,
	kPosteriorDBBenchmarkIndexGmm,
	kPosteriorDBBenchmarkIndexMax,
} PosteriorDBBenchmarkIndex;

/**
 *	@brief	Structure to hold benchmark results for all parameters.
 */
typedef struct
{
	double          means[kPosteriorDBBenchmarkMaxParameters];
	double          variances[kPosteriorDBBenchmarkMaxParameters];
	double          mins[kPosteriorDBBenchmarkMaxParameters];
	double          maxes[kPosteriorDBBenchmarkMaxParameters];
	const char *    parameterNames[kPosteriorDBBenchmarkMaxParameters];
	size_t          parameterCount;
	double          primaryOutput;
} PosteriorDBBenchmarkResult;

/**
 *	@brief	Run a PosteriorDB benchmark in UxHw single-shot mode (Bayes-Laplace
 *		posterior on a distributional `double`).
 *
 *	@param	benchmarkIndex	: Index of the benchmark to run.
 *	@param	result		: Pointer to result struct to populate.
 */
void
runPosteriorDBBenchmarkUxHw(
	size_t                          benchmarkIndex,
	PosteriorDBBenchmarkResult *    result);

/**
 *	@brief	Run a PosteriorDB benchmark once in Monte Carlo mode (self-normalised
 *		importance sampling, emitting one posterior sample as the primary output).
 *
 *	@param	benchmarkIndex		: Index of the benchmark to run.
 *	@param	numberOfSamples		: Number of inner importance samples.
 *	@param	result			: Pointer to result struct to populate.
 */
void
runPosteriorDBBenchmarkMonteCarlo(
	size_t                          benchmarkIndex,
	size_t                          numberOfSamples,
	PosteriorDBBenchmarkResult *    result);

/**
 *	@brief	Get the name of a benchmark by index.
 *
 *	@param	benchmarkIndex	: Index of the benchmark.
 *	@return	const char *	: Name string.
 */
const char *
getPosteriorDBBenchmarkName(size_t benchmarkIndex);

/*
 *	Per-benchmark entry points (defined in individual benchmark files). Each
 *	benchmark has a UxHw single-shot entry point and a Monte Carlo entry point.
 */
void
posteriorDBRunEightSchoolsUxHw(PosteriorDBBenchmarkResult * result);

void
posteriorDBRunEightSchoolsMonteCarlo(size_t numberOfSamples, PosteriorDBBenchmarkResult * result);

void
posteriorDBRunWellsDistUxHw(PosteriorDBBenchmarkResult * result);

void
posteriorDBRunWellsDistMonteCarlo(size_t numberOfSamples, PosteriorDBBenchmarkResult * result);

void
posteriorDBRunArKUxHw(PosteriorDBBenchmarkResult * result);

void
posteriorDBRunArKMonteCarlo(size_t numberOfSamples, PosteriorDBBenchmarkResult * result);

void
posteriorDBRunArma11UxHw(PosteriorDBBenchmarkResult * result);

void
posteriorDBRunArma11MonteCarlo(size_t numberOfSamples, PosteriorDBBenchmarkResult * result);

void
posteriorDBRunRadonUxHw(PosteriorDBBenchmarkResult * result);

void
posteriorDBRunRadonMonteCarlo(size_t numberOfSamples, PosteriorDBBenchmarkResult * result);

void
posteriorDBRunGmmUxHw(PosteriorDBBenchmarkResult * result);

void
posteriorDBRunGmmMonteCarlo(size_t numberOfSamples, PosteriorDBBenchmarkResult * result);
