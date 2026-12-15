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
#include "posteriordb-benchmarks.h"

/*
 *	One output per PosteriorDB benchmark, selected with `-S`. Each output is
 *	the posterior of the benchmark's primary parameter. The order matches
 *	`PosteriorDBBenchmarkIndex`.
 */
typedef enum
{
	kOutputVariableIndexEightSchools = 0,
	kOutputVariableIndexWellsDist,
	kOutputVariableIndexArK,
	kOutputVariableIndexArma11,
	kOutputVariableIndexRadon,
	kOutputVariableIndexGmm,
	kOutputVariableIndexMax,
} OutputVariableIndex;

/**
 *	@brief	Calculate the selected output(s) in UxHw single-shot mode. Each
 *		selected benchmark runs once and its output is the Bayes-Laplace
 *		posterior of its primary parameter, as a distributional `double`.
 *
 *	@param	outputSelect	: Output to compute, or `kOutputVariableIndexMax` for all outputs.
 *	@param	outputVariables	: Array to store the primary output per benchmark (one per `-S`).
 */
void
calculateOutputUxHw(
	size_t      outputSelect,
	double *    outputVariables);

/**
 *	@brief	Calculate the selected output in Monte Carlo mode. Each of the
 *		`numberOfMonteCarloIterations` iterations runs an independent
 *		importance-sampling estimate of the selected benchmark and emits one
 *		posterior sample into `monteCarloOutputSamples`.
 *
 *	@param	outputSelect			: Output to compute (a single output).
 *	@param	numberOfMonteCarloIterations	: Number of Monte Carlo iterations.
 *	@param	outputVariables			: Array to store the primary output per benchmark (one per `-S`).
 *	@param	monteCarloOutputSamples		: Array to store one output sample per iteration.
 */
void
calculateOutputMonteCarlo(
	size_t      outputSelect,
	size_t      numberOfMonteCarloIterations,
	double *    outputVariables,
	double *    monteCarloOutputSamples);
