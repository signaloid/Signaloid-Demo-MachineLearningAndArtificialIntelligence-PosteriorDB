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
#include <stdint.h>
#include <stdlib.h>
#include <stdbool.h>
#include <time.h>
#include "utilities.h"
#include "kernel.h"
#include "common.h"

int
main(int argc, char *  argv[])
{
	CommandLineArguments        arguments;
	double                      outputVariables[kOutputVariableIndexMax] = { 0 };
	const char *                applicationDescription = "PosteriorDB Benchmark Outputs";
	const char *                outputVariableDescriptions[kOutputVariableIndexMax];
	const char *                outputVariableNames[kOutputVariableIndexMax];
	char                        outputVariableNameBuffers[kOutputVariableIndexMax][kCommonConstantMaxCharsPerJSONVariableSymbol];
	kOutputVariableTypeIndex    outputVariableTypes[kOutputVariableIndexMax];
	double *                    monteCarloOutputSamples = NULL;
	MeanAndVariance             meanAndVariance;
	double                      benchmarkOutput         = 0.0;
	clock_t                     start                   = 0;
	clock_t                     end                     = 0;
	double                      cpuTimeUsedInSeconds    = 0.0;
	size_t                      benchmarkIndex;

	/*
	 *	Initialize benchmark descriptions from PosteriorDB benchmark names, and
	 *	matching variable-name strings used by the common JSON/human-output helpers.
	 *	Every output is the posterior of a benchmark's primary parameter, so every
	 *	output is a distribution.
	 */
	for (benchmarkIndex = 0; benchmarkIndex < (size_t) kOutputVariableIndexMax; benchmarkIndex++)
	{
		outputVariableDescriptions[benchmarkIndex] = getPosteriorDBBenchmarkName(benchmarkIndex);
		snprintf(
			outputVariableNameBuffers[benchmarkIndex],
			sizeof(outputVariableNameBuffers[benchmarkIndex]),
			"outputVariables[%zu]",
			benchmarkIndex
		);
		outputVariableNames[benchmarkIndex] = outputVariableNameBuffers[benchmarkIndex];
		outputVariableTypes[benchmarkIndex] = kOutputVariableTypeDistribution;
	}

	/*
	 *	Get command line arguments.
	 */
	if (getCommandLineArguments(argc, argv, &arguments) != kCommonConstantReturnTypeSuccess)
	{
		return EXIT_FAILURE;
	}

	/*
	 *	Allocate for `monteCarloOutputSamples` if in Monte Carlo mode. One posterior
	 *	sample is collected per iteration.
	 */
	if (arguments.common.isMonteCarloMode)
	{
		monteCarloOutputSamples = (double *) checkedMalloc(
			arguments.common.numberOfMonteCarloIterations * sizeof(double),
			__FILE__,
			__LINE__
		);
	}

	const bool isScalarOutputSelected = isSelectedOutputScalar(&arguments.common, outputVariableTypes, kOutputVariableIndexMax);

	/*
	 *	Start timing if timing is enabled or in benchmarking mode.
	 */
	if ((arguments.common.isTimingEnabled) || (arguments.common.isBenchmarkingMode))
	{
		start = clock();
	}

	/*
	 *	Dispatch to the mode-specific kernel. The Monte Carlo loop lives inside
	 *	`calculateOutputMonteCarlo` (one importance-sampling posterior sample per
	 *	iteration). UxHw mode runs each selected benchmark once inside
	 *	`calculateOutputUxHw` (Bayes-Laplace posterior).
	 */
	if (arguments.common.isMonteCarloMode)
	{
		calculateOutputMonteCarlo(
			arguments.common.outputSelect,
			arguments.common.numberOfMonteCarloIterations,
			outputVariables,
			monteCarloOutputSamples
		);

		/*
		 *	Approximate the cost of the third phase of Monte Carlo
		 *	(post-processing), by calculating the mean and variance.
		 */
		if (!isScalarOutputSelected)
		{
			meanAndVariance = calculateMeanAndVarianceOfDoubleSamples(
				monteCarloOutputSamples,
				arguments.common.numberOfMonteCarloIterations
			);
			outputVariables[arguments.common.outputSelect] = meanAndVariance.mean;
		}

		benchmarkOutput = outputVariables[arguments.common.outputSelect];
	}
	else
	{
		calculateOutputUxHw(
			arguments.common.outputSelect,
			outputVariables
		);

		if (arguments.common.isBenchmarkingMode)
		{
			benchmarkOutput = outputVariables[arguments.common.outputSelect];
		}
	}

	/*
	 *	Stop timing if timing is enabled or in benchmarking mode.
	 */
	if ((arguments.common.isTimingEnabled) || (arguments.common.isBenchmarkingMode))
	{
		end = clock();
		cpuTimeUsedInSeconds = ((double) (end - start)) / CLOCKS_PER_SEC;
	}

	/*
	 *	If in benchmarking mode, print timing result in a special format:
	 *		(1) Benchmark output (primary posterior mean)
	 *		(2) Time in microseconds
	 */
	if (arguments.common.isBenchmarkingMode)
	{
		printf("%lf %" PRIu64 "\n", benchmarkOutput, (uint64_t) (cpuTimeUsedInSeconds * 1000000));
	}
	/*
	 *	If not in benchmarking mode...
	 */
	else
	{
		/*
		 *	Print JSON outputs if in JSON output mode.
		 */
		if (arguments.common.isOutputJSONMode)
		{
			printJSONFormattedOutput(
				&arguments.common,
				monteCarloOutputSamples,
				outputVariables,
				outputVariableDescriptions,
				kOutputVariableIndexMax,
				applicationDescription,
				outputVariableTypes
			);
		}
		/*
		 *	Print human-consumable output if not in JSON output mode.
		 */
		else
		{
			printHumanConsumableOutput(
				&arguments.common,
				kOutputVariableIndexMax,
				outputVariables,
				outputVariableNames,
				outputVariableDescriptions,
				monteCarloOutputSamples,
				outputVariableTypes
			);
		}

		/*
		 *	Print timing if timing is enabled.
		 */
		if (arguments.common.isTimingEnabled)
		{
			printf("\nCPU time used: %lf seconds\n", cpuTimeUsedInSeconds);
		}
	}

	/*
	 *	Save the Monte Carlo samples to `data.out`.
	 */
	if (arguments.common.isMonteCarloMode)
	{
		saveMonteCarloDoubleDataToDataDotOutFile(
			monteCarloOutputSamples,
			(uint64_t) (cpuTimeUsedInSeconds * 1000000),
			isScalarOutputSelected ? 1 : arguments.common.numberOfMonteCarloIterations
		);
		free(monteCarloOutputSamples);
	}

	return EXIT_SUCCESS;
}
